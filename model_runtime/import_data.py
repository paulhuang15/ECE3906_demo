"""Read a user recording in memory; never train, write files or evaluate labels.

CSV/TSV and value-only XLSX tables are supported. The first non-empty row is
the header. Each subsequent non-empty row is one simultaneous measurement.
Import keeps the original samples: there is no resampling, interpolation,
filtering, padding, or guessed unit conversion.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import PurePosixPath
import posixpath
import re
import statistics
import xml.etree.ElementTree as ET
import zlib
from zipfile import BadZipFile, ZipFile

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 64
MAX_CELLS = 500_000
MAX_CELL_CHARS = 4096
MAX_SHEETS = 32
MAX_ZIP_MEMBERS = 256
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_XML_BYTES = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200
WINDOW_SAMPLES = 128
STRIDE_SAMPLES = 10
SAMPLE_RATE_HZ = 100
# Well below the overflow range of the downstream float32 statistics/network.
MAX_ABS_SIGNAL = 1e15
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
FORMULA = "\x00formula"


class ImportDataError(ValueError):
    """A recording or mapping that the user can correct."""


class _TableFormatError(ImportDataError):
    """A valid sheet that cannot be mapped; another sheet can still be chosen."""


def _filename(filename):
    if not isinstance(filename, str) or not filename.strip():
        raise ImportDataError("请选择带文件名的 CSV、TSV 或 XLSX 文件。")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or len(name) > 255 or any(ord(char) < 32 for char in name):
        raise ImportDataError("文件名无效或过长。")
    return name


def _check_upload(data, filename):
    name = _filename(filename)
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ImportDataError("文件为空。")
    if len(data) > MAX_FILE_BYTES:
        raise ImportDataError("文件不能超过 10 MiB。请先保存需要展示的记录片段。")
    extension = PurePosixPath(name).suffix.lower()
    if extension not in {".csv", ".tsv", ".xlsx"}:
        raise ImportDataError("只支持 CSV、TSV 和 XLSX；不支持 XLS、XLSM、JSON 或宏工作簿。")
    return name, extension


def _cell(value):
    value = "" if value is None else str(value).strip()
    if len(value) > MAX_CELL_CHARS:
        raise ImportDataError("单元格文本过长；请只保留数据表。")
    return value


def _table(rows, *, allow_empty=False):
    """Keep source row numbers; do not silently discard missing mapped values."""
    header = None
    values, source_rows = [], []
    total_cells = 0
    for row_number, raw in rows:
        row = [_cell(value) for value in raw]
        if not any(row):
            continue
        if len(row) > MAX_COLUMNS:
            raise ImportDataError(f"表格最多支持 {MAX_COLUMNS} 列。")
        total_cells += len(row)
        if total_cells > MAX_CELLS:
            raise ImportDataError("表格单元格过多；请仅保留所需列和记录。")
        if header is None:
            # Explicitly reject numeric first rows instead of losing a sample.
            try:
                for value in row:
                    float(value)
            except (ValueError, TypeError):
                pass
            else:
                raise _TableFormatError("第一非空行必须是表头，例如 time,current,voltage；不能直接从数字开始。")
            if any(value == FORMULA for value in row):
                raise _TableFormatError("表头不能使用 Excel 公式。")
            header = [value or f"未命名列 {i + 1}" for i, value in enumerate(row)]
            if any(len(value) > 256 for value in header):
                raise _TableFormatError("表头过长；请使用简短的列名。")
            continue
        if len(row) > len(header) and any(row[len(header):]):
            raise _TableFormatError(f"第 {row_number} 行的列数超过表头；请检查分隔符或表头。")
        row = row[:len(header)] + [""] * max(0, len(header) - len(row))
        values.append(row)
        source_rows.append(row_number)
        if len(values) > MAX_ROWS:
            raise ImportDataError(f"记录不能超过 {MAX_ROWS:,} 个采样点；请先截取需要展示的片段。")
    if header is None:
        if allow_empty:
            return [], [], []
        raise ImportDataError("表格为空，未找到表头。")
    if not values and not allow_empty:
        raise ImportDataError("表格只有表头，没有数据行。")
    return header, values, source_rows


def _text_table(data, extension, *, allow_empty=False):
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text, encoding = data.decode("utf-16"), "UTF-16"
        else:
            try:
                text, encoding = data.decode("utf-8-sig"), "UTF-8"
            except UnicodeDecodeError:
                text, encoding = data.decode("gb18030"), "GB18030"
    except UnicodeError as error:
        raise ImportDataError("无法读取文本编码；请另存为 UTF-8 CSV 或 TSV。") from error
    if "\x00" in text:
        raise ImportDataError("文本包含无效的空字符；请另存为 UTF-8。")
    delimiter = "\t" if extension == ".tsv" else ","
    if extension == ".csv":
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
        except csv.Error:
            pass
    try:
        table = _table(enumerate(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True), 1), allow_empty=allow_empty)
    except csv.Error as error:
        raise ImportDataError("CSV/TSV 格式无效；请检查引号和分隔符。") from error
    return *table, encoding, delimiter


def _xml(archive, name):
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise ImportDataError("XLSX 结构不完整，缺少工作表或工作簿信息。") from error
    if info.file_size > MAX_XML_BYTES:
        raise ImportDataError("XLSX 中的单个 XML 部件过大。")
    try:
        data = archive.read(info)
    except (BadZipFile, RuntimeError, OSError, NotImplementedError, EOFError, zlib.error) as error:
        raise ImportDataError("XLSX 压缩内容损坏或使用不支持的压缩方式。") from error
    # UTF-16/32 XML also has zero bytes; removing them makes the ASCII markup
    # visible to this guard. External entities and DTDs are never needed here.
    markup = data.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in markup or b"<!ENTITY" in markup:
        raise ImportDataError("XLSX XML 不允许包含 DTD 或实体定义。")
    return data


def _parse_xml(data):
    try:
        return ET.fromstring(data)
    # ValueError includes UnicodeError and unsupported multi-byte XML codecs.
    except (ET.ParseError, LookupError, ValueError) as error:
        raise ImportDataError("XLSX 的 XML 内容无效。") from error


def _validate_archive(archive):
    members = archive.infolist()
    if len(members) > MAX_ZIP_MEMBERS or len({item.filename for item in members}) != len(members):
        raise ImportDataError("XLSX 内部文件过多或存在重名部件。")
    total = 0
    for item in members:
        name = item.filename
        path = PurePosixPath(name)
        if "\\" in name or path.is_absolute() or ".." in path.parts or ":" in name:
            raise ImportDataError("XLSX 内含无效部件路径。")
        if item.flag_bits & 1:
            raise ImportDataError("不支持加密的 XLSX。")
        if "vbaproject" in name.lower():
            raise ImportDataError("不接受包含宏的工作簿；请另存为不含宏的 XLSX。")
        total += item.file_size
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ImportDataError("XLSX 解压后内容过大；请仅保留需要导入的表格。")
        if item.file_size > 1024 * 1024 and item.file_size > max(1, item.compress_size) * MAX_COMPRESSION_RATIO:
            raise ImportDataError("XLSX 压缩比例异常；请另存较小的表格。")


def _column_index(reference, row_number):
    address = re.fullmatch(r"([A-Za-z]+)([1-9][0-9]*)", reference)
    if address is None or int(address[2]) != row_number:
        raise ImportDataError("XLSX 的单元格地址无效。")
    result = 0
    for character in address[1].upper():
        result = result * 26 + ord(character) - ord("A") + 1
        if result > MAX_COLUMNS:
            raise ImportDataError(f"工作表最多支持 {MAX_COLUMNS} 列；请先删除无关列。")
    return result - 1


def _xlsx_table(data, selected, *, allow_empty=False):
    try:
        archive = ZipFile(io.BytesIO(data))
    except BadZipFile as error:
        raise ImportDataError("文件不是有效的 XLSX 工作簿。") from error
    with archive:
        _validate_archive(archive)
        workbook = _parse_xml(_xml(archive, "xl/workbook.xml"))
        relationships = _parse_xml(_xml(archive, "xl/_rels/workbook.xml.rels"))
        targets = {}
        for relation in relationships:
            target = relation.attrib.get("Target", "")
            if relation.attrib.get("TargetMode") == "External":
                targets[relation.attrib.get("Id")] = None
                continue
            normalized = posixpath.normpath(target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target))
            targets[relation.attrib.get("Id")] = normalized
        sheets_element = workbook.find(NS + "sheets")
        if sheets_element is None:
            raise ImportDataError("XLSX 未找到支持的工作表。")
        sheets = []
        sheet_targets = {}
        for sheet in sheets_element:
            name = sheet.attrib.get("name", "")
            if not name or name in sheet_targets:
                raise ImportDataError("XLSX 工作表名称无效或重复。")
            sheets.append(name)
            sheet_targets[name] = targets.get(sheet.attrib.get(REL + "id"))
        if not sheets or len(sheets) > MAX_SHEETS:
            raise ImportDataError(f"XLSX 必须包含 1–{MAX_SHEETS} 张工作表。")
        selected = sheets[0] if selected is None else selected
        if not isinstance(selected, str) or selected not in sheet_targets:
            raise ImportDataError("所选工作表不存在，请重新选择。")
        target = sheet_targets[selected]
        if not target or not target.startswith("xl/") or "\\" in target or ":" in target:
            raise ImportDataError("工作表指向不支持的外部或无效路径。")
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = _parse_xml(_xml(archive, "xl/sharedStrings.xml"))
            for item in shared:
                strings.append(_cell("".join(node.text or "" for node in item.iter(NS + "t"))))
                if len(strings) > MAX_CELLS:
                    raise ImportDataError("XLSX 共享文本过多。")
        sheet_bytes = _xml(archive, target)

        def rows():
            try:
                previous_row = 0
                for _, element in ET.iterparse(io.BytesIO(sheet_bytes), events=("end",)):
                    if element.tag != NS + "row":
                        continue
                    try:
                        row_number = int(element.attrib.get("r", "0"))
                    except ValueError as error:
                        raise ImportDataError("工作表行号无效。") from error
                    if row_number < 1 or row_number > MAX_ROWS + 10_000:
                        raise ImportDataError("工作表行号超出导入范围；请把数据移到表格顶部。")
                    if row_number <= previous_row:
                        raise ImportDataError("XLSX 工作表行号重复或顺序无效。")
                    previous_row = row_number
                    columns = {}
                    for cell in element:
                        if cell.tag != NS + "c":
                            continue
                        index = _column_index(cell.attrib.get("r", ""), row_number)
                        if index in columns:
                            raise ImportDataError("XLSX 同一行出现重复单元格。")
                        value = cell.find(NS + "v")
                        kind = cell.attrib.get("t")
                        if cell.find(NS + "f") is not None:
                            parsed = FORMULA
                        elif kind == "inlineStr":
                            parsed = "".join(node.text or "" for node in cell.iter(NS + "t"))
                        elif kind == "s":
                            try:
                                string_index = int(value.text) if value is not None else -1
                                if string_index < 0:
                                    raise ValueError()
                                parsed = strings[string_index]
                            except (ValueError, IndexError, TypeError) as error:
                                raise ImportDataError("XLSX 文本索引无效。") from error
                        elif kind in {"b", "e"}:
                            parsed = "[布尔值或错误值]"
                        else:
                            parsed = value.text if value is not None else ""
                        columns[index] = parsed
                    if columns:
                        yield row_number, [columns.get(index, "") for index in range(max(columns) + 1)]
                    element.clear()
            except ImportDataError:
                raise
            except (ET.ParseError, LookupError, ValueError) as error:
                raise ImportDataError("工作表 XML 内容无效。") from error

        sheet_rows = rows()
        try:
            table = _table(sheet_rows, allow_empty=allow_empty)
        except _TableFormatError as error:
            if not allow_empty:
                raise
            # Keep the sheet selector usable for numeric/formula cover pages.
            # ZIP, XML, limits and coordinate errors are deliberately not caught.
            # Finish parsing so a cover-page error cannot hide corrupt XML later.
            for _, remaining in sheet_rows:
                for value in remaining:
                    _cell(value)
            return [], [], [], sheets, selected, str(error)
        return *table, sheets, selected, None


def _read(data, filename, sheet, *, allow_empty=False):
    name, extension = _check_upload(data, filename)
    if extension == ".xlsx":
        header, values, source_rows, sheets, selected, preview_error = _xlsx_table(data, sheet, allow_empty=allow_empty)
        encoding, delimiter = None, None
    else:
        if sheet not in (None, "", "数据"):
            raise ImportDataError("CSV/TSV 只有一张数据表。")
        header, values, source_rows, encoding, delimiter = _text_table(data, extension, allow_empty=allow_empty)
        sheets, selected = ["数据"], "数据"
        preview_error = None
    return {"filename": name, "format": extension[1:], "header": header, "values": values,
            "source_rows": source_rows, "sheets": sheets, "selected_sheet": selected,
            "encoding": encoding, "delimiter": delimiter, "preview_error": preview_error}


def preview_upload(data: bytes, filename: str, sheet: str | None = None, manifest=None) -> dict:
    """Preview columns before mapping; this does not create predictions or labels."""
    table = _read(data, filename, sheet, allow_empty=True)
    preview = [["[公式：请粘贴为值]" if value == FORMULA else value for value in row]
               for row in table["values"][:8]]
    columns = [{"id": str(i), "index": i, "name": name, "label": name}
               for i, name in enumerate(table["header"])]
    return {"filename": table["filename"], "format": table["format"],
            "sheets": table["sheets"], "selected_sheet": table["selected_sheet"],
            "columns": columns, "preview": preview, "preview_rows": preview,
            "row_count": len(table["values"]), "data_row_count": len(table["values"]),
            "has_header": bool(columns), "encoding": table["encoding"], "delimiter": table["delimiter"],
            "preview_error": table["preview_error"],
            "warnings": [table["preview_error"]] if table["preview_error"] else [],
            "limits": {"max_file_bytes": MAX_FILE_BYTES, "max_samples": MAX_ROWS,
                       "min_samples": (manifest or {}).get("window_samples", WINDOW_SAMPLES), "max_columns": MAX_COLUMNS},
            "instructions": "第一非空行须为表头。每行一组同步测量；请选择时间、电流及原始单位；电压为可选显示。"}


def _mapping(value, count, label):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ImportDataError(f"请选择{label}列。")
    try:
        index = int(value)
    except (ValueError, TypeError) as error:
        raise ImportDataError(f"请选择有效的{label}列。") from error
    if index < 0 or index >= count:
        raise ImportDataError(f"{label}列不存在。")
    return index


def _number(value, row, label, factor):
    if value == FORMULA:
        raise ImportDataError(f"第 {row} 行的{label}是公式。请先在 Excel 中复制并粘贴为数值。")
    if not value:
        raise ImportDataError(f"第 {row} 行缺少{label}。不自动填补或丢弃采样点。")
    try:
        result = float(value) * factor
    except (ValueError, OverflowError) as error:
        raise ImportDataError(f"第 {row} 行的{label}不是数值：{value[:40]}") from error
    if not math.isfinite(result):
        raise ImportDataError(f"第 {row} 行的{label}必须是有限数值，不能使用 NaN、Inf 或溢出值。")
    if label != "时间" and abs(result) > MAX_ABS_SIGNAL:
        raise ImportDataError(f"第 {row} 行的{label}过大，无法安全进行模型数值计算；请检查单位。")
    return result


def import_record(data: bytes, filename: str, *, manifest, sheet=None,
                  time_column, current_column, voltage_column=None,
                  time_unit="s", current_unit="A", voltage_unit="V"):
    table = _read(data, filename, sheet)
    columns = [("time", time_column, "时间", {"s": 1., "ms": .001, "us": .000001, "µs": .000001}, time_unit),
               ("current_A", current_column, "电流", {"A": 1., "mA": .001}, current_unit)]
    if voltage_column not in (None, ""):
        columns.append(("voltage_V", voltage_column, "电压", {"V": 1., "mV": .001}, voltage_unit))
    elif "voltage_V" in manifest["input_signals"]:
        raise ImportDataError("当前模型要求电压输入。")
    indices, channels, factors = {}, {}, {}
    for name, value, label, units, unit in columns:
        indices[name] = _mapping(value, len(table["header"]), label)
        try:
            factors[name] = units[unit]
        except (KeyError, TypeError) as error:
            raise ImportDataError(f"{label}单位无效。") from error
        channels[name] = []
    if len(set(indices.values())) != len(indices):
        raise ImportDataError("时间、电流与可选电压必须选择不同列。")
    if len(table["values"]) < manifest["window_samples"]:
        raise ImportDataError(f"至少需要 {manifest['window_samples']} 个采样点。")
    for source_row, values in zip(table["source_rows"], table["values"]):
        for name, _, label, _, _ in columns:
            channels[name].append(_number(values[indices[name]], source_row, label, factors[name]))
    times = channels.pop("time")
    intervals = [b - a for a, b in zip(times, times[1:])]
    period = 1.0 / manifest["sample_rate_hz"]
    if any(not math.isfinite(x) or x <= 0 for x in intervals):
        raise ImportDataError("时间必须严格递增，不能重复、倒序或溢出。")
    if any(not period * .8 - 1e-6 <= x <= period * 1.2 + 1e-6 for x in intervals):
        raise ImportDataError(f"采样间隔不符合 {manifest['sample_rate_hz']} Hz（允许单步 ±20%）；不自动重采样。")
    mean_interval = math.fsum(intervals) / len(intervals)
    if not period * .95 - 1e-6 <= mean_interval <= period * 1.05 + 1e-6:
        raise ImportDataError(f"平均采样率不符合 {manifest['sample_rate_hz']} Hz（间隔允许 ±5%）。")
    if any(abs(x) > 1e6 for x in channels["current_A"]):
        raise ImportDataError("电流超出支持范围，请检查单位。")
    metadata = {"filename": table["filename"], "sheet": table["selected_sheet"],
                "sha256": hashlib.sha256(data).hexdigest(), "column_mapping": indices,
                "original_units": {"time": time_unit, "current_A": current_unit, "voltage_V": voltage_unit}}
    identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    record = {"id": f"imported-{identity}", "run_id": f"imported-{identity}",
              "split": "imported", "motor": "用户导入", "motor_id": "unknown", "label": None,
              "class_name": None, "class_index": None, "time_s": [x - times[0] for x in times],
              "source": metadata, "predictions": [], **channels}
    return {"record": record, "meta": {"sample_rate_hz": manifest["sample_rate_hz"],
            "observed_sample_rate_hz": 1 / mean_interval, "window_samples": manifest["window_samples"],
            "stride_samples": manifest["stride_samples"], "samples": len(times),
            "label_known": False, "resampled": False, "trained": False},
            "warnings": ["未提供真值，只做推理；不计算准确率，不加入原测试报告。",
                         "新设备和工况尚未验证；本模型识别空载/带载。"]}


