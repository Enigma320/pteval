from __future__ import annotations

import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


class cprint():
    """Print styled console messages with optional ANSI colors."""

    @staticmethod
    def _color_enabled() -> bool:
        if os.environ.get("NO_COLOR"):
            return False
        isatty = getattr(sys.stdout, "isatty", None)
        try:
            return bool(isatty and isatty())
        except Exception:
            return False

    @classmethod
    def _style(cls, code: str, text: str) -> str:
        if not cls._color_enabled():
            return text
        return "\033[{}m{}\033[00m".format(code, text)

    @classmethod
    def info(cls, string: str):
        print(cls._style("1", "->[INFO]: {}".format(string)))

    @classmethod
    def warning(cls, string: str):
        print(cls._style("33", "pteval->[WARNING]: {}".format(string)))

    @classmethod
    def error(cls, string: str):
        print(cls._style("91", "pteval->[ERROR]: {}".format(string)))

    @classmethod
    def success(cls, string: str):
        print(cls._style("32", "pteval->[DONE]: {}".format(string)))

    @classmethod
    def header(cls, string: str):
        print(cls._style("1", string))

    @classmethod
    def _header(cls, string: str):
        return cls._style("1", string)

def fx_str_len(_str, length:int=12, pattern = ' ')-> str:
    """Pad or truncate a value to a fixed string length.

    Args:
        _str: Value to format.
        length (int, optional): Target length. Defaults to ``12``.
        pattern (str, optional): Fill character. Defaults to a space.

    Returns:
        str: String with the requested length.
    """

    res_str = str(_str)

    if len(res_str)<length:
        filler = -(len(res_str)-length)
        res_str = res_str + pattern * filler
    elif len(res_str)>length:
        res_str = res_str[:length]
    return res_str

def adjust_dict_vals(_dict: Dict[str, Any], num: Union[int, float], _precision: int = 3) -> Dict[str, Any]:
    """Divide dictionary values by ``num`` and round them.

    Args:
        _dict (Dict[str, Any]): Mapping of names to values. Two-number tuples
            become ``"mean±std"`` strings. Status strings are kept unchanged.
        num (Union[int, float]): Divisor used to convert to display units.
        _precision (int, optional): Decimal places. Defaults to ``3``.

    Returns:
        Dict[str, Any]: A new dictionary with scaled values.
    """

    # if isinstance(next(iter(_dict.values())), Tuple):# avg , std formating - for inferencing
    #     for idx, item in _dict.items():
    #         new_val_mean = item[0] if num==1 else item[0] / num
    #         new_val_std = item[1] if num==1 else item[1] / num

    #         new_val_mean = round(new_val_mean, _precision)
    #         new_val_std = round(new_val_std, _precision)

    #         _dict[idx] = f"{new_val_mean}±{new_val_std}"
    # else:
    #     for idx, val in _dict.items():
    #         new_val = val if num==1 else val / num
    #         _dict[idx] = round(new_val, _precision)

    # return _dict

    result: Dict[str, Any] = {}
    for idx, val in _dict.items():
        if isinstance(val, tuple) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val):
            new_val_mean = val[0] if num == 1 else val[0] / num
            new_val_std = val[1] if num == 1 else val[1] / num
            result[idx] = f"{round(new_val_mean, _precision)}±{round(new_val_std, _precision)}"
        elif isinstance(val, (int, float)):
            new_val = val if num == 1 else val / num
            result[idx] = round(new_val, _precision)
        else:
            # Preserve status strings such as "OutOfMem" or "ERROR"
            result[idx] = val
    return result

def numerical_unit_to_num(symbol:str)-> float:
    """Return the numeric multiplier for a unit symbol.

    Args:
        symbol (str): Unit symbol such as ``'K'``, ``'M'``, ``'B'``, ``'G'``,
            or ``'T'``. Case is ignored.

    Returns:
        float: Multiplier for the symbol, or ``1`` if it is not recognized.
    """
    symbol = symbol.lower()

    mapper = {
        'k': 1e3,
        'm': 1e6,
        'b': 1e9, #in common numerical notations
        'g': 1e9,
        't': 1e12,
    }

    return mapper.get(symbol, 1)

def time_unit_to_millisecond(symbol:str)-> Optional[float]:
    """
    Converts a time unit symbol to its equivalent value in milliseconds.

    Args:
        symbol (str): The time unit symbol to convert. Supported symbols are:
                      'ns' for nanoseconds,
                      'µs' for microseconds,
                      'ms' for milliseconds,
                      's' for seconds,
                      'm' for minutes,
                      'h' for hours,
                      'd' for days.

    Returns:
        Optional[float]: The equivalent value in milliseconds. If the symbol is not recognized, returns None.

    Example:
        >>> time_unit_to_millisecond('s')
        1000
        >>> time_unit_to_millisecond('m')
        60000
        >>> time_unit_to_millisecond('h')
        3600000
    """
    symbol = symbol.lower()

    mapper = {
        'ns': 1e-6,
        'µs': 1e-3,
        'μs': 1e-3,
        'us': 1e-3,
        'ms': 1, #in common numerical notations
        's': 1000,
        'm': 60000,
        'h': 3600000,
        'd': 86400000,
    }

    return mapper.get(symbol, None)

def get_time_unit(milliseconds_list:List)-> Tuple[Union[int, float], str]:
    """Choose a time unit from the mean of durations in milliseconds.

    Args:
        milliseconds_list (List): Time durations in milliseconds.

    Returns:
        Tuple[Union[int, float], str]: Divisor and unit symbol such as ``'ms'``
        or ``'s'``. Returns ``(1, 'ms')`` when no positive value is given.
    """

    div, symbol, mean = 1, 'ms' , 0

    valid_nums = [
        x for x in milliseconds_list
        if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
    ]
    if not valid_nums:
        return 1, 'ms'

    mean = sum(valid_nums) / len(valid_nums)

    if mean < 1e-3:
        div, symbol = 1e-6, 'ns'  # nanosecond
    elif mean < 1:
        div, symbol = 1e-3, 'µs'  # microsecond
    elif mean < 1000:
        div, symbol = 1, 'ms'
    elif mean < 60000:
        div, symbol = 1000, 's'
    elif mean < 3600000:
        div, symbol = 60000, 'm'
    else:
        div, symbol = 3600000, 'h'

    return div, symbol

def get_numerical_unit(num_list:List, is_common_num=False)-> Tuple[Union[int, float], str]:
    r"""Choose a numeric unit from the mean of a list of numbers.

    Args:
        num_list (List): Numeric values. Non-numeric and non-positive items are
            ignored.
        is_common_num (bool, optional): If ``True``, use ``'B'`` for billions;
            otherwise use ``'G'``. Defaults to ``False``.

    Returns:
        Tuple[Union[int, float], str]: Divisor and unit symbol. Returns
        ``(1, '')`` when no valid value is given. Values below ``1e3`` return
        ``(1, '')``; then ``K``, ``M``, ``B`` or ``G``, and ``T`` for ``1e12``
        and above.

    Examples:
        >>> get_numerical_unit([1000, 2000, 3000])
        (1000, 'K')
        >>> get_numerical_unit([1e9, 2e9, 3e9], is_common_num=True)
        (1e9, 'B')
    """

    div = 1
    symbol = ''
    mean = 0

    valid_nums = [
        x for x in num_list
        if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
    ]
    if not valid_nums:
        return 1, ''

    mean = sum(valid_nums) / len(valid_nums)

    '''
    mapper = {
        'K': 1e3,
        'M': 1e6,
        'B': 1e9,#in common numerical notation
        'G': 1e9,
        'T': 1e12,
    }
    '''
    """
        def format_size(x: int) -> str:
        if x > 1e8:
            return "{:.1f}G".format(x / 1e9)
        if x > 1e5:
            return "{:.1f}M".format(x / 1e6)
        if x > 1e2:
            return "{:.1f}K".format(x / 1e3)
        return str(x)

    """

    if mean < 1e3:
        return (div, symbol)
    elif mean >= 1e12:
        div, symbol = 1e12, 'T'
    elif mean >= 1e9:
        div, symbol = 1e9, 'B' if is_common_num else 'G'
    elif mean >= 1e6:
        div, symbol = 1e6, 'M'
    elif mean >= 1e3:
        div, symbol = 1e3, 'K'

    return div, symbol

def fancy_printer(inp_dic:dict, title:str ='Values', padding=(2,1), separate_rows=False)->None:
    r"""Print a dictionary as a formatted table.

    Args:
        inp_dic (dict): Values to print.
        title (str, optional): Title for the value column. Defaults to
            ``'Values'``.
        padding (tuple, optional): Padding for keys and values. Defaults to
            ``(2, 1)``.
        separate_rows (bool, optional): If ``True``, separate rows with a
            line. Defaults to ``False``.

    Returns:
        None

    Examples:
        >>> fancy_printer({'Name': 'Alice', 'Age': 30}, title='Details')
    """
    if not inp_dic:
        return

    min_lnk = 10
    min_linv = 10
    max_k = max(len(str(item)) for item in inp_dic.keys())
    max_v = max(len(str(item)) for item in inp_dic.values())
    lnk = max(min_lnk,max_k)
    lnv = max(min_linv, max_v, len(str(title)))
    hf = fx_str_len('*',lnk+lnv+sum(padding)*2+3,'*')#header and footer and 3 is number of | sybmbol
    sepR = fx_str_len('-',lnk+lnv+sum(padding)*2+3,'-')#rows seperetor

    sepR = '+' + fx_str_len("", lnk + sum(padding) , "-")+ '+' + fx_str_len("", lnv + sum(padding) , "-") + '+'

    # header of table
    print(hf)
    cprint.header( '|' + ' '*padding[0] + fx_str_len('Model', lnk) + padding[1]*' ' +
           '|' + ' '*padding[0] + fx_str_len(title, lnv) + padding[1]*' ' +'|')

    print(sepR.replace('-','='))

    is_f_row = True # is the first row
    for k, v in inp_dic.items():
        #print(sepR.replace('-','=')) if is_f_row  else print(sepR); is_f_row = False
        if separate_rows and not is_f_row:
            print(sepR)
        is_f_row = False

        print( '|'+' '*padding[0] + fx_str_len(k, lnk) + padding[1]*' ' +
               '|'+' '*padding[0] + fx_str_len(v, lnv) + padding[1]*' ' +'|')

    print(hf)



def normalize_export_format(export_format: str) -> str:
    """Validate and normalize an export format name.

    Args:
        export_format (str): One of ``'csv'``, ``'markdown'`` (alias ``'md'``),
            ``'latex'`` (alias ``'tex'``), or ``'json'``.

    Returns:
        str: The normalized format name.

    Raises:
        ValueError: If ``export_format`` is not supported.
    """
    fmt = str(export_format).lower()
    fmt = {"md": "markdown", "tex": "latex"}.get(fmt, fmt)
    if fmt not in ("csv", "markdown", "latex", "json"):
        raise ValueError(
            f"Unsupported export_format '{export_format}'. Use 'csv', 'markdown', 'latex', or 'json'."
        )
    return fmt


def _latex_escape(value: Any) -> str:
    """Escape special LaTeX characters in ``value``."""
    mapping = {
        "\\": r"\textbackslash{}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "±": r"$\pm$",
    }
    return "".join(mapping.get(char, char) for char in str(value))


def export_table(
    full_result: Dict[str, Dict[str, Any]],
    model_names: Optional[List[Any]] = None,
    export_format: str = "markdown",
    path: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> str:
    r"""Convert an ``evaluate_models`` result dictionary to a report-ready table string.

    Args:
        full_result (Dict[str, Dict[str, Any]]): Result dictionary returned by
            :func:`evaluate_models` (metric name -> {model name: value}).
        model_names (List[Any], optional): Ordered model names used as rows.
            Keys may be non-string objects; they are converted to strings only
            when rendered. If ``None``, names come from the first metric in
            ``full_result``.
        export_format (str, optional): Output format. One of ``'csv'``,
            ``'markdown'`` (alias ``'md'``), ``'latex'`` (alias ``'tex'``), or
            ``'json'``. JSON output maps each model name to a dict of metric values.
            Defaults to ``'markdown'``.
        path (str, optional): File path. If given, the table text is also written
            to this file with UTF-8 encoding. Defaults to ``None``.
        headers (Dict[str, str], optional): Optional display names keyed by metric
            name (for example ``{"size": "Size(KB)"}``). These labels are used
            in exported headers and JSON keys. Defaults to ``None``.

    Returns:
        str: The table as text.

    Raises:
        ValueError: If ``full_result`` is empty or ``export_format`` is not supported.

    Example:
        >>> result = {'num_par': {'model_1': 55}, 'size': {'model_1': 0.0002}}
        >>> print(export_table(result, export_format='markdown'), end='')
        | Model   | num_par | size   |
        |---------|---------|--------|
        | model_1 | 55      | 0.0002 |
    """
    if not full_result:
        raise ValueError("full_result must contain at least one metric.")

    fmt = normalize_export_format(export_format)

    metric_names = list(full_result.keys())
    header_map = headers or {}
    display_names = [header_map.get(metric, metric) for metric in metric_names]
    if model_names is None:
        model_names = list(full_result[metric_names[0]].keys())

    def cell(metric: str, model: Any) -> str:
        return str(full_result[metric].get(model, ""))

    if fmt == "json":
        import json

        payload = {
            str(model): {
                display_name: (
                    full_result[metric].get(model, "")
                    if full_result[metric].get(model) is not None
                    else ""
                )
                for metric, display_name in zip(metric_names, display_names)
            }
            for model in model_names
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    elif fmt == "csv":
        import csv
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["Model", *display_names])
        for model in model_names:
            writer.writerow([str(model), *[cell(metric, model) for metric in metric_names]])
        text = buffer.getvalue()
    elif fmt == "markdown":
        rows = [["Model", *display_names]]
        rows += [
            [str(model), *[cell(metric, model) for metric in metric_names]]
            for model in model_names
        ]

        def md_escape(value: str) -> str:
            return (
                value.replace("\r\n", "<br>")
                .replace("\n", "<br>")
                .replace("\r", "<br>")
                .replace("|", "\\|")
            )

        widths = [
            max(len(md_escape(row[i])) for row in rows) for i in range(len(rows[0]))
        ]

        def md_row(row: List[str]) -> str:
            return (
                "| "
                + " | ".join(
                    md_escape(value).ljust(widths[i]) for i, value in enumerate(row)
                )
                + " |"
            )

        lines = [md_row(rows[0]), "| " + " | ".join("-" * w for w in widths) + " |"]
        lines += [md_row(row) for row in rows[1:]]
        text = "\n".join(lines) + "\n"
    else:
        col_spec = "l" + "r" * len(metric_names)
        lines = [
            r"\begin{tabular}{" + col_spec + "}",
            r"\hline",
            " & ".join(_latex_escape(v) for v in ["Model", *display_names]) + r" \\",
            r"\hline",
        ]
        for model in model_names:
            values = [str(model), *[cell(metric, model) for metric in metric_names]]
            lines.append(" & ".join(_latex_escape(v) for v in values) + r" \\")
        lines += [r"\hline", r"\end{tabular}"]
        text = "\n".join(lines) + "\n"

    if path is not None:
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    return text


def parse_parameter_details(
    model: nn.Module,
    max_depth: int = 3,
    auto_unit: bool = True,
    report_shapes: bool = True,
    precision: int = 2,
    trainable_only: bool = True,
) -> Dict[str, str]:
    """Build a hierarchical parameter-count table for ``model`` (inspired by fvcore).

    Args:
        model (nn.Module): PyTorch model to inspect.
        max_depth (int, optional): Maximum module hierarchy depth to traverse.
            Defaults to ``3``.
        auto_unit (bool, optional): Whether to format counts with unit suffixes
            (``K``, ``M``, ``B``, ``T``). Defaults to ``True``.
        report_shapes (bool, optional): Whether to append tensor shapes next to
            leaf parameter counts. Defaults to ``True``.
        precision (int, optional): Decimal places used when ``auto_unit=True``.
            Defaults to ``2``.
        trainable_only (bool, optional): If ``True``, count only parameters with
            ``requires_grad=True``. If ``False``, include frozen parameters.
            Defaults to ``True``.

    Returns:
        Dict[str, str]: Mapping of indented parameter/module names (starting with
        ``"Total"``) to formatted parameter counts (and optional shapes).
    """
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}.")

    parameter_sizes: Dict[str, int] = defaultdict(int)
    parameter_shapes: Dict[str, Tuple[int, ...]] = {}
    uninit_types = tuple(
        t
        for t in (
            getattr(torch.nn.parameter, "UninitializedParameter", None),
            getattr(torch.nn.parameter, "UninitializedBuffer", None),
        )
        if isinstance(t, type)
    )

    for full_name, param in model.named_parameters():
        if uninit_types and isinstance(param, uninit_types):
            continue
        if trainable_only and not param.requires_grad:
            continue
        parameter_shapes[full_name] = tuple(param.shape)
        param_size = param.numel()
        name_parts = full_name.split(".")

        for i in range(len(name_parts) + 1):
            prefix = ".".join(name_parts[:i])
            parameter_sizes[prefix] += param_size

    def formatter(num: int) -> str:
        return str(num)

    if auto_unit:
        def formatter(num: int) -> str:
            div, symb = get_numerical_unit([num], is_common_num=True)
            return str(round(num / div, precision)) + symb if div > 1 else str(num)

    out: Dict[str, str] = defaultdict(str)
    out["Total"] = formatter(parameter_sizes.get("", 0))

    def crowl_hierarchy(depth: int, prefix: str) -> None:
        """Traverse parameter hierarchy up to ``max_depth``."""
        if depth >= max_depth:
            return
        for param_name, num_par in parameter_sizes.items():
            if param_name.count(".") == depth and param_name.startswith(prefix):
                filler = " " * (depth + 1)

                if param_name in parameter_shapes:
                    val = filler + formatter(num_par)
                    if report_shapes:
                        val += " " + str(parameter_shapes[param_name])
                    out[filler + param_name] = val
                else:
                    out[filler + param_name] = filler + formatter(num_par)
                    crowl_hierarchy(depth + 1, param_name + ".")

    crowl_hierarchy(0, "")
    out.pop(" ", None)

    return dict(out)

# def parse_parameter_details(
#     model: nn.Module,
#     max_depth: int = 3,
#     auto_unit: bool = True,
#     report_shapes: bool = True,
#     precision: int = 2,
#     trainable_only: bool = True,
# ) -> Dict[str, str]:
#     """
#         Build a hierarchical parameter-count table for ``model`` (inspired by fvcore).
#     """
#     parameter_sizes = defaultdict(int)
#     parameter_shapes = {}

#     for full_name, param in model.named_parameters():
#         if trainable_only and not param.requires_grad:
#             continue
#         parameter_shapes[full_name] = tuple(param.shape)
#         param_size = param.numel()

#     #for full_name, param in model.named_parameters():
#     #    param_size = param.numel()
#         name_parts = full_name.split(".")

#         for i in range(len(name_parts) + 1):
#             prefix = ".".join(name_parts[:i])
#             parameter_sizes[prefix] += param_size
#     def formatter(num):
#             return str(num)

#     if auto_unit:
#         def formatter(num):
#             div, symb = get_numerical_unit([num], is_common_num=True)
#             return str(round(num / div, precision))+ symb if div > 1 else str(num)

#     out = defaultdict(str)
#     parameter_shapes = {param_name: tuple(param.shape) for param_name, param in model.named_parameters()}
#     out["Total"] = formatter(parameter_sizes.get("", 0))

#     def crowl_hierarchy(depth: int, prefix: str):
#         """ for better view in limit number of layers"""
#         if depth >= max_depth:
#             return
#         for param_name, num_par in parameter_sizes.items():
#             if param_name.count(".") == depth and param_name.startswith(prefix):
#                 filler = " " * (depth + 1)

#                 if param_name in parameter_shapes:
#                     val = filler + formatter(num_par)
#                     if report_shapes:
#                         val+= " "+ str(parameter_shapes[param_name])
#                     out.update({filler + param_name: val})
#                     #out.update({filler + param_name+" T": filler + formatter(num_par)})
#                 else:
#                     out.update({filler + param_name: filler + formatter(num_par)})
#                     crowl_hierarchy(depth + 1, param_name + ".")


#     crowl_hierarchy(0, "")
#     out.pop(" ", None)

#     return out

# def floating_decimals(num, dec)->str:
#     """ This function justifis float decimal Points/precision for :attr:`num` by :attr:`dec`"""

#     if dec is None:
#         return str(num)
#     elif not isinstance(dec, int):
#         raise ValueError(f"Expected int decimals but got [{type(dec)}]")
#     if not isinstance(num, float):
#         num = float(num)

#     prc = "{:."+str(dec)+"f}"
#     return prc.format(num)
