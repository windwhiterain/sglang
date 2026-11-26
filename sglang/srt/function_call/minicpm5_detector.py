import json
import logging
import re
from typing import Dict, List, Optional

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    get_schema_properties,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)

try:
    from lxml import etree as ET  # type: ignore

    _HAS_LXML = True
except Exception:  # pragma: no cover - environment may not have lxml
    import xml.etree.ElementTree as ET  # type: ignore

    _HAS_LXML = False

_FUNC_NAME_V1_REGEX = re.compile(r"<function\s+name=[\'\"]([^\'\"]+)[\'\"][^>]*>")
_PARAM_WITH_NAME_REGEX = re.compile(
    r"<param\s+name=[\'\"]([^\'\"]+)[\'\"]>([\s\S]*?)</param>", re.DOTALL
)
_PARAM_MISSING_NAME_REGEX = re.compile(r"<param(?![^>]*\bname=)[^>]*>", re.DOTALL)
# The param a call is still writing: its body runs to the end of the block so far.
_OPEN_PARAM_REGEX = re.compile(r"<param\s+name=['\"]([^'\"]+)['\"]>([\s\S]*)$", re.DOTALL)


def _param_value(raw: str) -> str:
    """A param's body as the arguments hold it: CDATA unwrapped, edges trimmed."""
    text = (raw or "").strip()
    if text.startswith("<![CDATA[") and text.endswith("]]>"):
        text = text[len("<![CDATA[") : -len("]]>")]
    return text.strip()


def get_argument_type(
    func_name: str, arg_key: str, name_to_tool: Dict[str, Tool]
) -> Optional[str]:
    tool = name_to_tool.get(func_name)
    if not tool:
        return None
    params = tool.function.parameters or {}
    if not isinstance(params, dict):
        return None
    return get_schema_properties(params).get(arg_key, {}).get("type")


def parse_arguments(json_value):
    try:
        try:
            parsed_value = json.loads(json_value)
        except (json.JSONDecodeError, TypeError):
            parsed_value = safe_literal_eval(json_value)
        return parsed_value, True
    except (ValueError, SyntaxError, TypeError):
        return json_value, False


class MiniCPM5Detector(BaseFormatDetector):
    """
    Detector for MiniCPM-4 models (V3 schema) adapted to the new chat template.

    Expected format example (multiple calls allowed):
      <function name="get_weather"><param name="city">北京</param><param name="date">2024-06-27</param></function>
      <function name="get_weather"><param name="city"><![CDATA[多行\n文本]]></param></function>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<function"
        self.eot_token = "</function>"
        self.func_call_regex = r"<function.*?</function>"
        # Whether the call now being written has already been announced by name.
        self._streamed_name = False

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a MiniCPM-4 V3 XML-styled tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        idx = text.find(self.bot_token)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_parts = []
        calls = []
        name_to_tool = {t.function.name: t for t in tools if t.function.name}
        tool_names = set(name_to_tool.keys())
        name_to_allowed_props = {}
        name_to_required = {}
        for name, t in name_to_tool.items():
            params = t.function.parameters or {}
            name_to_allowed_props[name] = set(get_schema_properties(params).keys())
            req = params.get("required", []) if isinstance(params, dict) else []
            try:
                name_to_required[name] = set(req)
            except Exception:
                name_to_required[name] = set()

        try:
            last_end = 0
            for m in re.finditer(self.func_call_regex, text, re.DOTALL):
                if m.start() > last_end:
                    normal_parts.append(text[last_end : m.start()])

                block = m.group(0)
                func_name = None
                arguments = {}
                parsed_ok = False
                param_invalid = False

                # Primary path: XML parsing (lxml preferred, stdlib fallback)
                try:
                    if _HAS_LXML:
                        try:
                            parser = ET.XMLParser(**{"strip_cdata": False})  # type: ignore[call-arg]
                        except TypeError:
                            parser = ET.XMLParser()
                        root = ET.fromstring(block, parser=parser)
                    else:
                        root = ET.fromstring(block)

                    if root.tag == "function":
                        func_node = root
                    else:
                        func_node = (
                            root.find("function") if hasattr(root, "find") else None
                        )

                    if func_node is not None:
                        func_name = (func_node.attrib.get("name") or "").strip()

                    args_node = (
                        func_node.find("arguments") if func_node is not None else None
                    )
                    param_nodes = []
                    if func_node is not None:
                        param_nodes = list(func_node.findall("param"))
                        if args_node is not None and not param_nodes:
                            param_nodes = list(args_node.findall("param"))

                    if func_node is not None:
                        seen_keys = set()
                        allowed_props = set()
                        if func_name in tool_names:
                            allowed_props = name_to_allowed_props.get(func_name, set())
                        has_invalid_param = False
                        for param in param_nodes:
                            key = param.attrib.get("name")
                            if not key:
                                has_invalid_param = True
                                break
                            if allowed_props and key not in allowed_props:
                                has_invalid_param = True
                                break
                            if key in seen_keys:
                                has_invalid_param = True
                                break
                            seen_keys.add(key)
                            val_text = param.text or ""
                            val_text = val_text.strip()
                            arg_type = get_argument_type(
                                func_name or "", key, name_to_tool
                            )
                            if arg_type != "string":
                                parsed_val, _ = parse_arguments(val_text)
                                arguments[key] = parsed_val
                            else:
                                arguments[key] = val_text
                        if has_invalid_param:
                            arguments.clear()
                            param_invalid = True
                    parsed_ok = bool(func_name)
                except Exception:
                    parsed_ok = False

                if not parsed_ok:
                    # Fallback path: regex extraction
                    try:
                        m_fn = _FUNC_NAME_V1_REGEX.search(block)
                        if m_fn:
                            func_name = (m_fn.group(1) or "").strip()
                        has_invalid_param = (
                            _PARAM_MISSING_NAME_REGEX.search(block) is not None
                        )
                        seen_keys = set()
                        allowed_props = set()
                        if func_name in tool_names:
                            allowed_props = name_to_allowed_props.get(func_name, set())
                        for pm in _PARAM_WITH_NAME_REGEX.finditer(block):
                            key = pm.group(1).strip()
                            if allowed_props and key not in allowed_props:
                                has_invalid_param = True
                                break
                            if key in seen_keys:
                                has_invalid_param = True
                                break
                            seen_keys.add(key)
                            val_text = pm.group(2) or ""
                            if val_text.startswith("<![CDATA[") and val_text.endswith(
                                "]]>"
                            ):
                                val_text = val_text[len("<![CDATA[") : -len("]]>")]
                            val_text = val_text.strip()
                            arg_type = get_argument_type(
                                func_name or "", key, name_to_tool
                            )
                            if arg_type != "string":
                                parsed_val, _ = parse_arguments(val_text)
                                arguments[key] = parsed_val
                            else:
                                arguments[key] = val_text
                        if has_invalid_param:
                            arguments.clear()
                            param_invalid = True
                        parsed_ok = bool(func_name)
                    except Exception:
                        parsed_ok = False

                if not func_name or func_name not in tool_names or param_invalid:
                    parsed_ok = False
                else:
                    req_props = name_to_required.get(func_name, set())
                    if req_props and not req_props.issubset(arguments.keys()):
                        parsed_ok = False

                if parsed_ok:
                    tool_call_obj = {"name": func_name, "parameters": arguments}
                    calls.extend(self.parse_base_json(tool_call_obj, tools))
                else:
                    normal_parts.append(block)

                last_end = m.end()

            if last_end < len(text):
                normal_parts.append(text[last_end:])

            return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            return StreamingParseResult(normal_text=text)

    def _append_tool_call(self, call, all_calls: List) -> None:
        if self.current_tool_id == -1:
            self.current_tool_id = 0
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = [""]

        while len(self.prev_tool_call_arr) <= self.current_tool_id:
            self.prev_tool_call_arr.append({})
        while len(self.streamed_args_for_tool) <= self.current_tool_id:
            self.streamed_args_for_tool.append("")

        index = self.current_tool_id
        full = call.parameters
        streamed = self.streamed_args_for_tool[index]
        # The reader accumulates the chunks it was sent, so only what it has not seen
        # travels: an open block already carried the arguments' prefix.
        keeps_prefix = full.startswith(streamed)
        remainder = full[len(streamed) :] if keeps_prefix else full
        self.prev_tool_call_arr[index] = {
            "name": call.name,
            "arguments": json.loads(full),
        }
        self.streamed_args_for_tool[index] = streamed + remainder
        call.tool_index = index
        self.current_tool_id += 1
        # A call whose whole body already went out owes the reader nothing more.
        announced = self._streamed_name
        self._streamed_name = False
        if remainder or not announced:
            call.parameters = remainder
            all_calls.append(call)

    def _arguments_so_far(
        self, block: str, func_name: str, name_to_tool: Dict[str, Tool]
    ) -> str:
        """The arguments JSON of an unfinished block, as far as it has arrived.

        # Invariant
        # The text is a prefix of what `detect_and_parse` returns for the finished
        # block: same order, same separators, same value normalization. A value still
        # arriving is spelled without its closing quote; a value whose type makes its
        # text differ from its JSON waits until it is complete, so a reader that
        # concatenates the chunks holds exactly the arguments the call ends with.
        """
        pieces = ["{"]
        separator = ""
        cursor = block.find(">") + 1
        for match in _PARAM_WITH_NAME_REGEX.finditer(block, cursor):
            key = match.group(1).strip()
            value = _param_value(match.group(2))
            if get_argument_type(func_name, key, name_to_tool) != "string":
                value, _ = parse_arguments(value)
            pieces.append(
                "%s%s: %s"
                % (
                    separator,
                    json.dumps(key, ensure_ascii=False),
                    json.dumps(value, ensure_ascii=False),
                )
            )
            separator = ", "
            cursor = match.end()
        open_match = _OPEN_PARAM_REGEX.search(block, cursor)
        if open_match:
            key = open_match.group(1).strip()
            arg_type = get_argument_type(func_name, key, name_to_tool)
            if arg_type is None or arg_type == "string":
                spelled = json.dumps(_param_value(open_match.group(2)), ensure_ascii=False)
                # No closing quote: the value is still growing.
                pieces.append(
                    "%s%s: %s"
                    % (separator, json.dumps(key, ensure_ascii=False), spelled[:-1])
                )
        return "".join(pieces)

    def _stream_open_block(self, block: str, tools: List[Tool], all_calls: List) -> None:
        """Announce a call still being written, then what its arguments grew by.

        # Invariant
        # One call index, one name: the name travels with the first chunk, and every
        # later chunk carries only the suffix that arrived since the last one.
        """
        match = _FUNC_NAME_V1_REGEX.search(block)
        if not match:
            return
        name = match.group(1).strip()
        name_to_tool = {t.function.name: t for t in tools if t.function.name}
        if self.current_tool_id == -1:
            self.current_tool_id = 0
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = [""]
        index = self.current_tool_id
        while len(self.streamed_args_for_tool) <= index:
            self.streamed_args_for_tool.append("")
        candidate = self._arguments_so_far(block, name, name_to_tool)
        streamed = self.streamed_args_for_tool[index]
        grew = candidate.startswith(streamed) and len(candidate) > len(streamed)
        delta = candidate[len(streamed) :] if grew else ""
        if grew:
            self.streamed_args_for_tool[index] = candidate
        if not self._streamed_name:
            self._streamed_name = True
            all_calls.append(ToolCallItem(tool_index=index, name=name, parameters=delta))
        elif delta:
            all_calls.append(ToolCallItem(tool_index=index, parameters=delta))

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        normal_parts = []
        all_calls = []

        while True:
            current_text = self._buffer
            start = current_text.find(self.bot_token)
            if start == -1:
                partial_len = self._ends_with_partial_token(
                    current_text, self.bot_token
                )
                if partial_len > 0:
                    self._buffer = current_text[-partial_len:]
                    emit = current_text[:-partial_len]
                else:
                    self._buffer = ""
                    emit = "" if self.current_tool_id > 0 else current_text
                if emit:
                    normal_parts.append(emit)
                break

            if start > 0:
                normal_parts.append(current_text[:start])
                current_text = current_text[start:]

            end = current_text.find(self.eot_token)
            if end == -1:
                self._buffer = current_text
                # The block is still being written: what the reader watches grow.
                self._stream_open_block(current_text, tools, all_calls)
                break

            block = current_text[: end + len(self.eot_token)]
            self._buffer = current_text[end + len(self.eot_token) :]

            result = self.detect_and_parse(block, tools=tools)
            for call in result.calls:
                self._append_tool_call(call, all_calls)

            if self.bot_token not in self._buffer:
                partial_len = self._ends_with_partial_token(
                    self._buffer, self.bot_token
                )
                if partial_len == 0:
                    emit = "" if self.current_tool_id > 0 else self._buffer
                    if emit:
                        normal_parts.append(emit)
                    self._buffer = ""
                break

        return StreamingParseResult(normal_text="".join(normal_parts), calls=all_calls)

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()
