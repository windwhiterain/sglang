#!/usr/bin/env python3
"""One card, several models: the request names the model, the rig swaps when idle.

A request for the resident model is proxied untouched -- bodies, headers and
streaming chunks pass through, so the memory-mask fields and the usage report
survive a hop they know nothing about. A request for another model is served
only when nothing is in flight: the resident unit is stopped, the named one is
started, and its readiness decides whether the request runs. With requests in
flight the answer is 503 busy, never a swap under a running turn.

Readiness is the backend's own /v1/models answering 200. A cold 35B load is
about 105 s, so the wait is generous; a failure reports what the last probe saw.
"""

import asyncio
import json
import logging
import os

from aiohttp import ClientSession, ClientTimeout, web

PORT = int(os.environ.get("RIG_PORT", "8310"))
KEY = os.environ.get("RIG_BACKEND_KEY", "sk-fake")
READY_TIMEOUT = float(os.environ.get("RIG_READY_TIMEOUT", "900"))
PROBE_INTERVAL = 2.0

# What this card can hold, one at a time. `unit` is a systemd --user unit whose
# backend listens on `port`; the two numbers are what the roster will state.
MODELS = {
    "minicpm5-2b": {
        "unit": "rig-2b.service",
        "port": 8313,
        "context": 32768,
        "unmasked_context": 20000,
        "note": "dense 2.5B bf16, fully resident; mask-capable sglang backend",
    },
    "minicpm47-35b-a3b": {
        "unit": "minicpm47-endpoint.service",
        "port": 8312,
        "context": 262144,
        "unmasked_context": 115776,
        "note": "int4 35B-A3B with the experts on UVA CPU offload",
    },
}

LOG = logging.getLogger("rigd")
# The published name of the 35B before this rig held two models. A caller whose
# roster still spells it that way is answered by the same backend, and the model
# list keeps the two names this rig actually holds.
ALIASES = {"minicpm4.7-35b-a3b": "minicpm47-35b-a3b"}
# Framing belongs to each hop: a forwarded Transfer-Encoding next to the
# Content-Length aiohttp computes is two answers to one question, and the
# upstream parser refuses the pair.
HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection",
               "keep-alive", "te", "trailer", "upgrade", "expect",
               "accept-encoding"}


class Busy(Exception):
    pass


class Unavailable(Exception):
    pass


class Rig:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.inflight = 0
        self.resident = None
        self.session = None

    async def start(self, app):
        self.session = ClientSession(timeout=ClientTimeout(total=None, sock_read=None))

    async def stop(self, app):
        await self.session.close()

    def base(self, model):
        return "http://127.0.0.1:%d" % MODELS[model]["port"]

    async def backend_answers(self, model):
        try:
            async with self.session.get(self.base(model) + "/v1/models",
                                          headers={"Authorization": "Bearer " + KEY},
                                          timeout=ClientTimeout(total=5)) as response:
                return response.status == 200
        except Exception:
            return False

    async def unit(self, action, name):
        process = await asyncio.create_subprocess_exec(
            "systemctl", "--user", action, name,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await process.communicate()
        if process.returncode != 0:
            LOG.warning("systemctl --user %s %s: %s", action, name, output.decode()[-300:])

    async def wait_ready(self, model):
        deadline = asyncio.get_event_loop().time() + READY_TIMEOUT
        while asyncio.get_event_loop().time() < deadline:
            if await self.backend_answers(model):
                return
            await asyncio.sleep(PROBE_INTERVAL)
        raise Unavailable(
            "%s did not answer /v1/models within %ds; its unit log is the place to look"
            % (model, READY_TIMEOUT)
        )

    async def resident_from_probe(self):
        for model in MODELS:
            if await self.backend_answers(model):
                return model
        return None

    async def ensure(self, model):
        """Make `model` the resident one, or say why it cannot be."""
        if model not in MODELS:
            raise KeyError(model)
        if self.resident == model and await self.backend_answers(model):
            return
        async with self.lock:
            # Double-checked: another request may have finished the swap while
            # this one waited for the lock.
            if self.resident == model and await self.backend_answers(model):
                return
            if self.inflight > 0:
                raise Busy(
                    "%s is serving %d request(s); this rig swaps models only when idle"
                    % (self.resident or "no model", self.inflight)
                )
            # Everything this rig knows about stops: a manually started unit is
            # just as much in the way as the one this rig started.
            for other, spec in MODELS.items():
                if other != model:
                    await self.unit("stop", spec["unit"])
            self.resident = None
            LOG.info("switching to %s", model)
            await self.unit("start", MODELS[model]["unit"])
            await self.wait_ready(model)
            self.resident = model
            LOG.info("%s is resident", model)

    async def proxy(self, request, model, body):
        headers = {key: value for key, value in request.headers.items()
                   if key.lower() not in HOP_HEADERS}
        url = self.base(model) + request.path_qs
        self.inflight += 1
        try:
            async with self.session.request(request.method, url, data=body,
                                            headers=headers, allow_redirects=False) as upstream:
                if upstream.status >= 400:
                    detail = await upstream.read()
                    LOG.warning("upstream %s %s -> %s: %r", model, request.path,
                                upstream.status, detail[:600])
                    return web.Response(status=upstream.status, body=detail,
                                        content_type=upstream.content_type)
                response = web.StreamResponse(status=upstream.status)
                response.headers.update(
                    {key: value for key, value in upstream.headers.items()
                     if key.lower() not in ("content-length", "transfer-encoding", "content-encoding",
                                            "connection")}
                )
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
                await response.write_eof()
                return response
        finally:
            self.inflight -= 1


async def models(request):
    rig = request.app["rig"]
    return web.json_response({"object": "list", "data": [
        {"id": name, "object": "model", "owned_by": "rig",
         "max_model_len": spec["context"],
         "max_unmasked_model_len": spec["unmasked_context"],
         "root": name, "parent": None, "note": spec["note"]}
        for name, spec in MODELS.items()
    ]})


async def health(request):
    rig = request.app["rig"]
    return web.json_response({
        "resident": rig.resident,
        "inflight": rig.inflight,
        "switching": rig.lock.locked(),
        "models": {name: spec["port"] for name, spec in MODELS.items()},
    })


async def passthrough(request):
    rig = request.app["rig"]
    if request.method == "POST":
        raw = await request.read()
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            LOG.warning(
                "body is not JSON: %d bytes, content-type=%r, content-encoding=%r, head=%r",
                len(raw), request.headers.get("Content-Type"),
                request.headers.get("Content-Encoding"), raw[:160],
            )
            return web.json_response({"error": {"message": "body is not JSON"}}, status=400)
        model = body.get("model") if isinstance(body, dict) else None
    else:
        model = request.query.get("model")
        raw = b""
    LOG.info("arrive %s %s model=%r bytes=%d", request.method, request.path, model, len(raw))
    model = ALIASES.get(model, model)
    if not model:
        LOG.warning("refuse: no model named")
        return web.json_response(
            {"error": {"message": "a request to this rig must name its model",
                       "models": list(MODELS)}}, status=400)
    if model not in MODELS:
        LOG.warning("refuse: unknown model %r", model)
        return web.json_response(
            {"error": {"message": "this rig does not hold %r" % (model,),
                       "models": list(MODELS)}}, status=400)
    try:
        await rig.ensure(model)
    except Busy as error:
        return web.json_response({"error": {"message": str(error), "type": "busy"}},
                                 status=503, headers={"Retry-After": "30"})
    except Unavailable as error:
        return web.json_response({"error": {"message": str(error), "type": "unavailable"}},
                                 status=503, headers={"Retry-After": "60"})
    return await rig.proxy(request, model, raw)


def build():
    app = web.Application(client_max_size=0)
    rig = Rig()
    app["rig"] = rig
    app.on_startup.append(rig.start)
    app.on_cleanup.append(rig.stop)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_route("*", "/v1/{tail:.*}", passthrough)
    return app


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # The parser refuses a malformed request before any handler runs; its
    # reason is DEBUG on this logger, so a harness request that never reaches
    # a handler is diagnosed from this line.
    logging.getLogger("aiohttp.server").setLevel(logging.DEBUG)
    app = build()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    LOG.info("rig on :%d, holding %s", PORT, ", ".join(MODELS))
    app["rig"].resident = await app["rig"].resident_from_probe()
    LOG.info("resident at start: %s", app["rig"].resident)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
