#define NOMINMAX
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <commctrl.h>
#include <knownfolders.h>
#include <objbase.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "resource.h"

#pragma comment(lib, "Comctl32.lib")
#pragma comment(lib, "Ole32.lib")
#pragma comment(lib, "Shell32.lib")
#pragma comment(lib, "Uuid.lib")

namespace {

constexpr UINT WM_ANALYSIS_DONE = WM_APP + 1;
constexpr UINT WM_ANALYSIS_PROGRESS = WM_APP + 2;
constexpr size_t kResultColumnCount = 23;
constexpr int kGraphToggleSectorsId = 2001;
constexpr int kGraphSectorLabelId = 2002;
constexpr int kGraphSectorEditId = 2003;
constexpr int kGraphSectorApplyId = 2004;
constexpr int kGraphScopeLabelId = 2005;
constexpr int kGraphScopeComboId = 2006;
constexpr int kMaxGraphSectors = 12;

enum ControlId {
    IDC_SOURCE = 1001,
    IDC_ANALYSIS_MODE,
    IDC_TIMEFRAME,
    IDC_MARGIN,
    IDC_LEVERAGE,
    IDC_SPLIT_IN,
    IDC_SPLIT_OUT,
    IDC_LOCAL_MIN,
    IDC_LOCAL_MAX,
    IDC_LOCAL_HORIZON,
    IDC_LOCAL_HORIZON_MAX,
    IDC_TICK_PATH,
    IDC_SYMBOLS,
    IDC_ANALYZE,
    IDC_OPEN_CSV,
    IDC_SHORTCUT,
    IDC_RESULTS,
    IDC_LOG,
    IDC_PROGRESS,
    IDC_PROGRESS_TEXT,
};

const wchar_t* kDefaultSymbols =
    L"EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD, NZDUSD, XAUUSD, BTCUSD";

const wchar_t* kDefaultTickPath =
    L"C:\\Users\\User\\source\\repos\\PairsAnalysisApplication\\MainApplication\\bin\\Release\\net8.0-windows\\tick_store_v2";

HINSTANCE g_instance = nullptr;
HWND g_main = nullptr;
HWND g_source = nullptr;
HWND g_analysis_mode = nullptr;
HWND g_timeframe = nullptr;
HWND g_margin = nullptr;
HWND g_leverage = nullptr;
HWND g_split_in = nullptr;
HWND g_split_out = nullptr;
HWND g_local_min = nullptr;
HWND g_local_max = nullptr;
HWND g_local_horizon = nullptr;
HWND g_local_horizon_max = nullptr;
HWND g_tick_path = nullptr;
HWND g_symbols = nullptr;
HWND g_analyze = nullptr;
HWND g_open_csv = nullptr;
HWND g_shortcut = nullptr;
HWND g_results = nullptr;
HWND g_log = nullptr;
HWND g_progress = nullptr;
HWND g_progress_text = nullptr;

HFONT g_font = nullptr;
HFONT g_font_bold = nullptr;
HFONT g_font_title = nullptr;
HBRUSH g_brush_window = nullptr;
HBRUSH g_brush_panel = nullptr;
HBRUSH g_brush_edit = nullptr;

std::wstring g_exe_path;
std::wstring g_exe_dir;
std::wstring g_data_dir;
std::wstring g_last_results_path;
std::wstring g_last_summary_path;
std::atomic_bool g_running{false};
int g_sort_column = -1;
bool g_sort_ascending = true;
ULONGLONG g_analysis_start_tick = 0;

struct ResultRow {
    std::vector<std::wstring> fields;
};

struct CurvePoint {
    std::wstring date;
    std::wstring period;
    double pnl = 0.0;
    double cumulative = 0.0;
};

struct GraphData {
    std::wstring title;
    std::vector<CurvePoint> points;
    bool sector_mode = false;
    int sector_count = 6;
    int day_count = 0;
    int scope = 0;
    HWND toggle_sectors = nullptr;
    HWND sector_label = nullptr;
    HWND sector_edit = nullptr;
    HWND sector_apply = nullptr;
    HWND scope_label = nullptr;
    HWND scope_combo = nullptr;
};

std::vector<ResultRow> g_all_rows;

struct ProcessResult {
    DWORD exit_code = 1;
    std::wstring output;
};

struct AnalysisPayload {
    DWORD exit_code = 1;
    std::wstring output;
};

struct ProgressPayload {
    int percent = 0;
    std::wstring message;
};

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) {
        return {};
    }
    int needed = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (needed <= 0) {
        needed = MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
        if (needed <= 0) {
            return L"";
        }
        std::wstring out(needed, L'\0');
        MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), out.data(), needed);
        return out;
    }
    std::wstring out(needed, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), needed);
    return out;
}

std::string WideToUtf8(const std::wstring& text) {
    if (text.empty()) {
        return {};
    }
    int needed = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    std::string out(needed, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), needed, nullptr, nullptr);
    return out;
}

std::wstring GetLastErrorText(DWORD error_code) {
    LPWSTR message = nullptr;
    FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        error_code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&message),
        0,
        nullptr);

    std::wstring result = message ? message : L"Unknown error";
    if (message) {
        LocalFree(message);
    }
    return result;
}

std::wstring GetWindowTextString(HWND hwnd) {
    int len = GetWindowTextLengthW(hwnd);
    std::wstring text(len + 1, L'\0');
    if (len > 0) {
        GetWindowTextW(hwnd, text.data(), len + 1);
    }
    text.resize(len);
    return text;
}

void SetControlText(HWND hwnd, const std::wstring& text) {
    SetWindowTextW(hwnd, text.c_str());
}

std::wstring Trim(std::wstring value) {
    auto not_space = [](wchar_t ch) { return !iswspace(ch); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}

std::vector<std::wstring> ParseSymbols(const std::wstring& text) {
    std::vector<std::wstring> symbols;
    std::wstring current;
    for (wchar_t ch : text) {
        if (ch == L',' || ch == L';' || ch == L'\r' || ch == L'\n' || ch == L'\t' || ch == L' ') {
            std::wstring token = Trim(current);
            if (!token.empty()) {
                std::transform(token.begin(), token.end(), token.begin(), [](wchar_t ch) { return static_cast<wchar_t>(towupper(ch)); });
                symbols.push_back(token);
            }
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    std::wstring token = Trim(current);
    if (!token.empty()) {
        std::transform(token.begin(), token.end(), token.begin(), [](wchar_t ch) { return static_cast<wchar_t>(towupper(ch)); });
        symbols.push_back(token);
    }

    std::sort(symbols.begin(), symbols.end());
    symbols.erase(std::unique(symbols.begin(), symbols.end()), symbols.end());
    return symbols;
}

std::wstring JsonEscape(const std::wstring& text) {
    std::wostringstream out;
    for (wchar_t ch : text) {
        switch (ch) {
            case L'\\':
                out << L"\\\\";
                break;
            case L'"':
                out << L"\\\"";
                break;
            case L'\b':
                out << L"\\b";
                break;
            case L'\f':
                out << L"\\f";
                break;
            case L'\n':
                out << L"\\n";
                break;
            case L'\r':
                out << L"\\r";
                break;
            case L'\t':
                out << L"\\t";
                break;
            default:
                if (ch < 0x20) {
                    wchar_t buffer[8]{};
                    swprintf_s(buffer, L"\\u%04x", static_cast<unsigned int>(ch));
                    out << buffer;
                } else {
                    out << ch;
                }
                break;
        }
    }
    return out.str();
}

bool WriteUtf8File(const std::wstring& path, const std::wstring& text) {
    std::ofstream file(std::filesystem::path(path), std::ios::binary);
    if (!file) {
        return false;
    }
    std::string bytes = WideToUtf8(text);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return file.good();
}

std::wstring ReadUtf8File(const std::wstring& path) {
    std::ifstream file(std::filesystem::path(path), std::ios::binary);
    if (!file) {
        return {};
    }
    std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::wstring wide = Utf8ToWide(bytes);
    if (!wide.empty() && wide.front() == 0xFEFF) {
        wide.erase(wide.begin());
    }
    return wide;
}

std::wstring FormatDurationSeconds(ULONGLONG total_seconds) {
    ULONGLONG hours = total_seconds / 3600;
    ULONGLONG minutes = (total_seconds % 3600) / 60;
    ULONGLONG seconds = total_seconds % 60;

    std::wostringstream out;
    if (hours > 0) {
        out << hours << L":";
        if (minutes < 10) out << L"0";
    }
    out << minutes << L":";
    if (seconds < 10) out << L"0";
    out << seconds;
    return out.str();
}

void PostAnalysisProgress(int percent, const std::wstring& message) {
    percent = std::max(0, std::min(percent, 100));
    auto* payload = new ProgressPayload{percent, message};
    PostMessageW(g_main, WM_ANALYSIS_PROGRESS, 0, reinterpret_cast<LPARAM>(payload));
}

bool TryHandleProgressLine(const std::string& utf8_line) {
    constexpr const char* prefix = "PROGRESS|";
    constexpr size_t prefix_len = 9;
    if (utf8_line.rfind(prefix, 0) != 0) {
        return false;
    }

    size_t next = utf8_line.find('|', prefix_len);
    if (next == std::string::npos) {
        return true;
    }

    int percent = std::atoi(utf8_line.substr(prefix_len, next - prefix_len).c_str());
    std::wstring message = Utf8ToWide(utf8_line.substr(next + 1));
    PostAnalysisProgress(percent, message);
    return true;
}

std::wstring GetComboText(HWND combo) {
    int index = static_cast<int>(SendMessageW(combo, CB_GETCURSEL, 0, 0));
    if (index == CB_ERR) {
        return {};
    }
    int len = static_cast<int>(SendMessageW(combo, CB_GETLBTEXTLEN, index, 0));
    std::wstring text(len, L'\0');
    SendMessageW(combo, CB_GETLBTEXT, index, reinterpret_cast<LPARAM>(text.data()));
    return text;
}

std::wstring SourceCodeFromUi() {
    std::wstring source = GetComboText(g_source);
    if (source == L"Только MT5") {
        return L"mt5";
    }
    if (source == L"Только локальные тики") {
        return L"ticks";
    }
    return L"mt5_ticks";
}

std::wstring NumberTextOrDefault(HWND edit, const wchar_t* fallback) {
    std::wstring value = Trim(GetWindowTextString(edit));
    if (value.empty()) {
        value = fallback;
    }
    std::replace(value.begin(), value.end(), L',', L'.');
    return value;
}

std::wstring BuildSettingsJson() {
    std::vector<std::wstring> symbols = ParseSymbols(GetWindowTextString(g_symbols));
    if (symbols.empty()) {
        symbols = ParseSymbols(kDefaultSymbols);
    }

    std::wostringstream json;
    json << L"{\n";
    json << L"  \"symbols\": [";
    for (size_t i = 0; i < symbols.size(); ++i) {
        if (i) {
            json << L", ";
        }
        json << L"\"" << JsonEscape(symbols[i]) << L"\"";
    }
    json << L"],\n";
    std::wstring timeframe = GetComboText(g_timeframe);
    std::wstring data_source = (timeframe == L"TICK") ? L"ticks" : L"mt5";
    std::wstring mode_text = GetComboText(g_analysis_mode);
    std::wstring analysis_mode = mode_text.find(L"N-bar") != std::wstring::npos ? L"local_nbar" : L"time_windows";
    json << L"  \"analysis_mode\": \"" << JsonEscape(analysis_mode) << L"\",\n";
    json << L"  \"timeframe\": \"" << JsonEscape(timeframe) << L"\",\n";
    json << L"  \"source\": \"" << JsonEscape(data_source) << L"\",\n";
    json << L"  \"tick_store_path\": \"" << JsonEscape(GetWindowTextString(g_tick_path)) << L"\",\n";
    json << L"  \"margin_usd\": " << NumberTextOrDefault(g_margin, L"50") << L",\n";
    json << L"  \"leverage\": " << NumberTextOrDefault(g_leverage, L"100") << L",\n";
    json << L"  \"split_in_sample_pct\": " << NumberTextOrDefault(g_split_in, L"60") << L",\n";
    json << L"  \"split_out_sample_pct\": " << NumberTextOrDefault(g_split_out, L"40") << L",\n";
    json << L"  \"commission_per_lot_usd\": 7,\n";
    json << L"  \"lot_notional_usd\": 100000,\n";
    json << L"  \"max_window_hours\": 24,\n";
    json << L"  \"local_min_bars\": " << NumberTextOrDefault(g_local_min, L"2") << L",\n";
    json << L"  \"local_max_bars\": " << NumberTextOrDefault(g_local_max, L"5") << L",\n";
    json << L"  \"local_horizon_min_bars\": " << NumberTextOrDefault(g_local_horizon, L"1") << L",\n";
    json << L"  \"local_horizon_max_bars\": " << NumberTextOrDefault(g_local_horizon_max, L"3") << L",\n";
    json << L"  \"local_horizon_bars\": " << NumberTextOrDefault(g_local_horizon_max, L"3") << L",\n";
    json << L"  \"min_observations\": 20,\n";
    json << L"  \"min_in_sample_trades\": 30,\n";
    json << L"  \"min_oos_trades\": 15,\n";
    json << L"  \"row_limit\": 600,\n";
    json << L"  \"time_shift_hours\": 0\n";
    json << L"}\n";
    return json.str();
}

void AppendLog(const std::wstring& text) {
    int len = GetWindowTextLengthW(g_log);
    SendMessageW(g_log, EM_SETSEL, len, len);
    SendMessageW(g_log, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(text.c_str()));
}

void ReplaceLog(const std::wstring& text) {
    SetControlText(g_log, text);
}

void UpdateProgressUi(int percent, const std::wstring& message) {
    percent = std::max(0, std::min(percent, 100));
    if (g_progress) {
        SendMessageW(g_progress, PBM_SETPOS, percent, 0);
    }

    std::wostringstream text;
    text << L"Прогресс: " << percent << L"%";
    if (g_analysis_start_tick > 0 && percent > 0 && percent < 100) {
        ULONGLONG elapsed_ms = GetTickCount64() - g_analysis_start_tick;
        ULONGLONG eta_ms = elapsed_ms * static_cast<ULONGLONG>(100 - percent) / static_cast<ULONGLONG>(percent);
        text << L" | ETA ~ " << FormatDurationSeconds(eta_ms / 1000);
    }
    if (!message.empty()) {
        text << L" | " << message;
    }
    SetControlText(g_progress_text, text.str());
}

std::wstring ParentPath(const std::wstring& path) {
    return std::filesystem::path(path).parent_path().wstring();
}

std::wstring FindBridgeScript() {
    std::vector<std::filesystem::path> candidates = {
        std::filesystem::path(g_exe_dir) / L"bridge" / L"mt5_time_pattern_bridge.py",
        std::filesystem::path(g_exe_dir) / L".." / L".." / L"bridge" / L"mt5_time_pattern_bridge.py",
        std::filesystem::current_path() / L"bridge" / L"mt5_time_pattern_bridge.py",
    };

    for (const auto& candidate : candidates) {
        std::error_code ec;
        auto absolute = std::filesystem::weakly_canonical(candidate, ec);
        if (!ec && std::filesystem::exists(absolute)) {
            return absolute.wstring();
        }
        if (std::filesystem::exists(candidate)) {
            return candidate.wstring();
        }
    }
    return {};
}

ProcessResult RunProcessCapture(std::wstring command_line, const std::wstring& working_dir) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0)) {
        return {1, L"CreatePipe failed: " + GetLastErrorText(GetLastError())};
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = write_pipe;
    startup.hStdError = write_pipe;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION process{};
    std::vector<wchar_t> mutable_command(command_line.begin(), command_line.end());
    mutable_command.push_back(L'\0');

    BOOL ok = CreateProcessW(
        nullptr,
        mutable_command.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        working_dir.empty() ? nullptr : working_dir.c_str(),
        &startup,
        &process);

    CloseHandle(write_pipe);

    if (!ok) {
        std::wstring error = L"CreateProcess failed: " + GetLastErrorText(GetLastError()) + L"\r\nКоманда: " + command_line;
        CloseHandle(read_pipe);
        return {1, error};
    }

    std::string output;
    std::string pending;
    char buffer[4096];
    DWORD bytes_read = 0;
    while (ReadFile(read_pipe, buffer, sizeof(buffer), &bytes_read, nullptr) && bytes_read > 0) {
        pending.append(buffer, buffer + bytes_read);
        size_t newline = std::string::npos;
        while ((newline = pending.find('\n')) != std::string::npos) {
            std::string line = pending.substr(0, newline);
            pending.erase(0, newline + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (!TryHandleProgressLine(line)) {
                output.append(line);
                output.push_back('\n');
            }
        }
    }
    if (!pending.empty()) {
        if (!pending.empty() && pending.back() == '\r') {
            pending.pop_back();
        }
        if (!TryHandleProgressLine(pending)) {
            output.append(pending);
        }
    }

    WaitForSingleObject(process.hProcess, INFINITE);

    DWORD exit_code = 1;
    GetExitCodeProcess(process.hProcess, &exit_code);

    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    CloseHandle(read_pipe);

    return {exit_code, Utf8ToWide(output)};
}

std::vector<std::wstring> ParseCsvLine(const std::wstring& line) {
    std::vector<std::wstring> fields;
    std::wstring current;
    bool quoted = false;

    for (size_t i = 0; i < line.size(); ++i) {
        wchar_t ch = line[i];
        if (ch == L'"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == L'"') {
                current.push_back(L'"');
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (ch == L';' && !quoted) {
            fields.push_back(current);
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(current);
    return fields;
}

std::wstring ToLower(std::wstring text) {
    std::transform(text.begin(), text.end(), text.begin(), [](wchar_t ch) { return static_cast<wchar_t>(towlower(ch)); });
    return text;
}

bool TryParseNumber(const std::wstring& text, double* value) {
    std::wstring normalized = Trim(text);
    std::replace(normalized.begin(), normalized.end(), L',', L'.');
    if (normalized.empty()) {
        return false;
    }
    wchar_t* end = nullptr;
    double parsed = wcstod(normalized.c_str(), &end);
    if (end == normalized.c_str() || *end != L'\0') {
        return false;
    }
    *value = parsed;
    return true;
}

int CompareFields(const std::wstring& left, const std::wstring& right) {
    double left_number = 0.0;
    double right_number = 0.0;
    if (TryParseNumber(left, &left_number) && TryParseNumber(right, &right_number)) {
        if (left_number < right_number) return -1;
        if (left_number > right_number) return 1;
        return 0;
    }
    std::wstring left_lower = ToLower(left);
    std::wstring right_lower = ToLower(right);
    if (left_lower < right_lower) return -1;
    if (left_lower > right_lower) return 1;
    return 0;
}

void ClearResults() {
    ListView_DeleteAllItems(g_results);
}

void InsertResultRow(int display_index, size_t source_index) {
    std::vector<std::wstring> fields = g_all_rows[source_index].fields;
    while (fields.size() < kResultColumnCount) {
        fields.push_back(L"");
    }
    if (fields.size() > 4) {
        if (fields[4] == L"LONG") {
            fields[4] = L"Рост";
        } else if (fields[4] == L"SHORT") {
            fields[4] = L"Падение";
        }
    }

    LVITEMW item{};
    item.mask = LVIF_TEXT | LVIF_PARAM;
    item.iItem = display_index;
    item.pszText = fields[0].data();
    item.lParam = static_cast<LPARAM>(source_index);
    int inserted = ListView_InsertItem(g_results, &item);
    for (int col = 1; col < static_cast<int>(std::min(fields.size(), kResultColumnCount)); ++col) {
        ListView_SetItemText(g_results, inserted, col, fields[col].data());
    }
}

void DisplayResults() {
    ClearResults();
    for (size_t i = 0; i < g_all_rows.size(); ++i) {
        InsertResultRow(static_cast<int>(i), i);
    }
}

void SortResultsByColumn(int column) {
    if (column < 0 || column >= static_cast<int>(kResultColumnCount)) {
        return;
    }
    if (g_sort_column == column) {
        g_sort_ascending = !g_sort_ascending;
    } else {
        g_sort_column = column;
        g_sort_ascending = true;
    }

    std::stable_sort(g_all_rows.begin(), g_all_rows.end(), [column](const ResultRow& a, const ResultRow& b) {
        std::wstring left = column < static_cast<int>(a.fields.size()) ? a.fields[column] : L"";
        std::wstring right = column < static_cast<int>(b.fields.size()) ? b.fields[column] : L"";
        int cmp = CompareFields(left, right);
        return g_sort_ascending ? (cmp < 0) : (cmp > 0);
    });
    DisplayResults();
}

void LoadResultsCsv(const std::wstring& path) {
    ClearResults();
    g_all_rows.clear();
    std::wstring text = ReadUtf8File(path);
    std::wistringstream stream(text);
    std::wstring line;
    bool header = true;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == L'\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (header) {
            header = false;
            continue;
        }
        ResultRow row;
        row.fields = ParseCsvLine(line);
        g_all_rows.push_back(std::move(row));
    }
    DisplayResults();
}

double ParseDoubleInvariant(std::wstring value) {
    value = Trim(value);
    std::replace(value.begin(), value.end(), L',', L'.');
    if (value.empty()) {
        return 0.0;
    }
    return wcstod(value.c_str(), nullptr);
}

std::vector<CurvePoint> LoadCurveCsv(const std::wstring& path) {
    std::vector<CurvePoint> points;
    std::wstring text = ReadUtf8File(path);
    std::wistringstream stream(text);
    std::wstring line;
    bool header = true;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == L'\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (header) {
            header = false;
            continue;
        }
        std::vector<std::wstring> fields = ParseCsvLine(line);
        if (fields.size() < 5) {
            continue;
        }
        CurvePoint point;
        point.date = fields[0];
        point.period = fields[1];
        point.pnl = ParseDoubleInvariant(fields[3]);
        point.cumulative = ParseDoubleInvariant(fields[4]);
        points.push_back(point);
    }
    return points;
}

std::vector<std::wstring> UniqueCurveDates(const std::vector<CurvePoint>& points) {
    std::vector<std::wstring> dates;
    dates.reserve(points.size());
    for (const auto& point : points) {
        if (point.date.empty()) {
            continue;
        }
        if (std::find(dates.begin(), dates.end(), point.date) == dates.end()) {
            dates.push_back(point.date);
        }
    }
    return dates;
}

std::vector<CurvePoint> FilterCurvePoints(const GraphData* data) {
    std::vector<CurvePoint> filtered;
    if (!data) {
        return filtered;
    }
    if (data->scope == 0) {
        return data->points;
    }

    const wchar_t* period = data->scope == 1 ? L"IN" : L"OOS";
    for (const auto& point : data->points) {
        if (point.period == period) {
            filtered.push_back(point);
        }
    }
    return filtered;
}

int VisibleGraphDayCount(const GraphData* data) {
    std::vector<CurvePoint> filtered = FilterCurvePoints(data);
    return static_cast<int>(UniqueCurveDates(filtered).size());
}

int ClampSectorCount(int requested, int day_count) {
    if (day_count <= 1) {
        return 1;
    }
    int max_count = std::min(kMaxGraphSectors, day_count);
    return std::max(2, std::min(requested, max_count));
}

std::wstring SectorButtonText(const GraphData* data) {
    std::wostringstream text;
    text << (data && data->sector_mode ? L"Общий график" : L"Разбить на секторы")
         << L" (дней: " << (data ? VisibleGraphDayCount(data) : 0) << L")";
    return text.str();
}

int ReadSectorCountFromEdit(GraphData* data) {
    if (!data || !data->sector_edit) {
        return 1;
    }
    wchar_t buffer[32]{};
    GetWindowTextW(data->sector_edit, buffer, static_cast<int>(std::size(buffer)));
    int requested = _wtoi(buffer);
    int clamped = ClampSectorCount(requested, VisibleGraphDayCount(data));
    std::wostringstream normalized;
    normalized << clamped;
    SetWindowTextW(data->sector_edit, normalized.str().c_str());
    return clamped;
}

void LayoutGraphControls(HWND hwnd, GraphData* data) {
    if (!data || !data->toggle_sectors) {
        return;
    }
    RECT rc{};
    GetClientRect(hwnd, &rc);
    int y = 56;
    MoveWindow(data->toggle_sectors, 24, y, 250, 28, TRUE);
    MoveWindow(data->sector_label, 292, y + 4, 150, 22, TRUE);
    MoveWindow(data->sector_edit, 444, y, 64, 28, TRUE);
    MoveWindow(data->sector_apply, 516, y, 104, 28, TRUE);
    MoveWindow(data->scope_label, 650, y + 4, 70, 22, TRUE);
    MoveWindow(data->scope_combo, 724, y, 180, 120, TRUE);
}

void UpdateGraphControls(GraphData* data) {
    if (!data || !data->toggle_sectors) {
        return;
    }

    int visible_days = VisibleGraphDayCount(data);
    if (data->sector_mode && visible_days <= 1) {
        data->sector_mode = false;
    }

    std::wstring button_text = SectorButtonText(data);
    SetWindowTextW(data->toggle_sectors, button_text.c_str());

    BOOL show_sector_controls = data->sector_mode ? TRUE : FALSE;
    ShowWindow(data->sector_label, show_sector_controls ? SW_SHOW : SW_HIDE);
    ShowWindow(data->sector_edit, show_sector_controls ? SW_SHOW : SW_HIDE);
    ShowWindow(data->sector_apply, show_sector_controls ? SW_SHOW : SW_HIDE);
    ShowWindow(data->scope_label, SW_SHOW);
    ShowWindow(data->scope_combo, SW_SHOW);
    EnableWindow(data->toggle_sectors, visible_days > 1 ? TRUE : FALSE);
}

std::vector<std::vector<CurvePoint>> SplitCurveIntoDaySectors(const std::vector<CurvePoint>& points, int sector_count) {
    std::vector<std::wstring> dates = UniqueCurveDates(points);
    sector_count = ClampSectorCount(sector_count, static_cast<int>(dates.size()));
    std::vector<std::vector<CurvePoint>> sectors(static_cast<size_t>(sector_count));
    if (dates.empty() || sector_count <= 0) {
        return sectors;
    }

    for (int sector = 0; sector < sector_count; ++sector) {
        size_t first_day = static_cast<size_t>(sector) * dates.size() / static_cast<size_t>(sector_count);
        size_t after_last_day = static_cast<size_t>(sector + 1) * dates.size() / static_cast<size_t>(sector_count);
        if (after_last_day <= first_day) {
            after_last_day = std::min(dates.size(), first_day + 1);
        }
        const std::wstring& first_date = dates[first_day];
        const std::wstring& last_date = dates[after_last_day - 1];
        for (const auto& point : points) {
            if (point.date >= first_date && point.date <= last_date) {
                sectors[static_cast<size_t>(sector)].push_back(point);
            }
        }
    }
    return sectors;
}

double MaxDrawdownUsd(const std::vector<double>& cumulative_values) {
    double peak = 0.0;
    double max_drawdown = 0.0;
    for (double value : cumulative_values) {
        peak = std::max(peak, value);
        max_drawdown = std::max(max_drawdown, peak - value);
    }
    return max_drawdown;
}

void DrawPnlPanel(HDC hdc, const std::vector<CurvePoint>& points, const std::wstring& label, RECT plot, bool show_split_marker) {
    if (plot.right <= plot.left || plot.bottom <= plot.top) {
        return;
    }

    HBRUSH plot_brush = CreateSolidBrush(RGB(18, 22, 38));
    FillRect(hdc, &plot, plot_brush);
    DeleteObject(plot_brush);

    HPEN grid_pen = CreatePen(PS_SOLID, 1, RGB(58, 66, 94));
    HPEN axis_pen = CreatePen(PS_SOLID, 1, RGB(170, 180, 210));
    HPEN line_pen = CreatePen(PS_SOLID, 2, RGB(90, 210, 150));
    HPEN split_pen = CreatePen(PS_DOT, 1, RGB(226, 184, 87));

    SelectObject(hdc, GetStockObject(NULL_BRUSH));
    SelectObject(hdc, axis_pen);
    Rectangle(hdc, plot.left, plot.top, plot.right, plot.bottom);

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(230, 178, 79));
    SelectObject(hdc, g_font_bold);
    RECT label_rect{plot.left + 8, plot.top + 4, plot.right - 8, plot.top + 28};
    DrawTextW(hdc, label.c_str(), -1, &label_rect, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

    if (points.empty()) {
        SetTextColor(hdc, RGB(235, 241, 255));
        SelectObject(hdc, g_font);
        RECT empty{plot.left + 8, plot.top + 34, plot.right - 8, plot.bottom - 8};
        DrawTextW(hdc, L"Нет сделок.", -1, &empty, DT_LEFT | DT_TOP | DT_END_ELLIPSIS);
        DeleteObject(grid_pen);
        DeleteObject(axis_pen);
        DeleteObject(line_pen);
        DeleteObject(split_pen);
        return;
    }

    std::vector<double> cumulative_values;
    cumulative_values.reserve(points.size());
    double cumulative = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
    int wins = 0;
    for (const auto& point : points) {
        cumulative += point.pnl;
        cumulative_values.push_back(cumulative);
        min_y = std::min(min_y, cumulative);
        max_y = std::max(max_y, cumulative);
        if (point.pnl > 0.0) {
            ++wins;
        }
    }
    if (max_y - min_y < 0.01) {
        max_y += 1.0;
        min_y -= 1.0;
    }

    SelectObject(hdc, grid_pen);
    for (int i = 1; i <= 4; ++i) {
        int y = plot.top + (plot.bottom - plot.top) * i / 5;
        MoveToEx(hdc, plot.left, y, nullptr);
        LineTo(hdc, plot.right, y);
    }

    auto y_to_screen = [&](double value) {
        double ratio = (value - min_y) / (max_y - min_y);
        return plot.bottom - static_cast<int>(ratio * (plot.bottom - plot.top));
    };

    int zero_y = y_to_screen(0.0);
    SelectObject(hdc, axis_pen);
    MoveToEx(hdc, plot.left, zero_y, nullptr);
    LineTo(hdc, plot.right, zero_y);

    std::vector<POINT> polyline;
    polyline.reserve(points.size());
    for (size_t i = 0; i < cumulative_values.size(); ++i) {
        int x = plot.left;
        if (cumulative_values.size() > 1) {
            x += (plot.right - plot.left) * static_cast<int>(i) / static_cast<int>(cumulative_values.size() - 1);
        }
        polyline.push_back({x, y_to_screen(cumulative_values[i])});
    }

    if (show_split_marker && points.size() > 2) {
        for (size_t i = 1; i < points.size(); ++i) {
            if (points[i - 1].period == L"IN" && points[i].period == L"OOS") {
                int split_x = plot.left + (plot.right - plot.left) * static_cast<int>(i) / static_cast<int>(points.size() - 1);
                SelectObject(hdc, split_pen);
                MoveToEx(hdc, split_x, plot.top + 2, nullptr);
                LineTo(hdc, split_x, plot.bottom - 2);
                SetTextColor(hdc, RGB(226, 184, 87));
                SelectObject(hdc, g_font);
                TextOutW(hdc, split_x + 6, plot.top + 28, L"OOS", 3);
                break;
            }
        }
    }

    SelectObject(hdc, line_pen);
    if (polyline.size() >= 2) {
        Polyline(hdc, polyline.data(), static_cast<int>(polyline.size()));
    }

    double win_rate = static_cast<double>(wins) * 100.0 / static_cast<double>(points.size());
    double ev = cumulative / static_cast<double>(points.size());
    double max_drawdown = MaxDrawdownUsd(cumulative_values);

    SetTextColor(hdc, RGB(235, 241, 255));
    SelectObject(hdc, g_font);
    std::wostringstream info;
    info << std::fixed << std::setprecision(2)
         << L"Сделок: " << points.size()
         << L"    Win: " << win_rate << L"%"
         << L"    EV: $" << ev
         << L"    Итог: $" << cumulative
         << L"    Max DD: $" << max_drawdown;
    RECT info_rect{plot.left + 8, plot.bottom - 48, plot.right - 8, plot.bottom - 24};
    DrawTextW(hdc, info.str().c_str(), -1, &info_rect, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

    std::wstring range = points.front().date + L" .. " + points.back().date;
    RECT date_rect{plot.left + 8, plot.bottom - 25, plot.right - 8, plot.bottom - 4};
    DrawTextW(hdc, range.c_str(), -1, &date_rect, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

    DeleteObject(grid_pen);
    DeleteObject(axis_pen);
    DeleteObject(line_pen);
    DeleteObject(split_pen);
}

LRESULT CALLBACK GraphWindowProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
            auto* data = reinterpret_cast<GraphData*>(create->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(data));
            if (data) {
                data->day_count = static_cast<int>(UniqueCurveDates(data->points).size());
                data->sector_count = ClampSectorCount(data->sector_count, data->day_count);
                data->toggle_sectors = CreateWindowExW(0, L"BUTTON", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 0, 0, 10, 10, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphToggleSectorsId)), g_instance, nullptr);
                data->sector_label = CreateWindowExW(0, L"STATIC", L"Количество секторов", WS_CHILD, 0, 0, 10, 10, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphSectorLabelId)), g_instance, nullptr);
                data->sector_edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_TABSTOP | ES_NUMBER, 0, 0, 10, 10, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphSectorEditId)), g_instance, nullptr);
                data->sector_apply = CreateWindowExW(0, L"BUTTON", L"Применить", WS_CHILD | WS_TABSTOP, 0, 0, 10, 10, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphSectorApplyId)), g_instance, nullptr);
                data->scope_label = CreateWindowExW(0, L"STATIC", L"Период", WS_CHILD | WS_VISIBLE, 0, 0, 10, 10, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphScopeLabelId)), g_instance, nullptr);
                data->scope_combo = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 10, 120, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kGraphScopeComboId)), g_instance, nullptr);
                SendMessageW(data->scope_combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Все сделки"));
                SendMessageW(data->scope_combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"In-sample"));
                SendMessageW(data->scope_combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"OOS"));
                SendMessageW(data->scope_combo, CB_SETCURSEL, 0, 0);
                for (HWND control : {data->toggle_sectors, data->sector_label, data->sector_edit, data->sector_apply, data->scope_label, data->scope_combo}) {
                    if (control) {
                        SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
                    }
                }
                std::wostringstream sectors;
                sectors << data->sector_count;
                SetWindowTextW(data->sector_edit, sectors.str().c_str());
                UpdateGraphControls(data);
                LayoutGraphControls(hwnd, data);
            }
            return 0;
        }
        case WM_SIZE: {
            auto* data = reinterpret_cast<GraphData*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            LayoutGraphControls(hwnd, data);
            InvalidateRect(hwnd, nullptr, TRUE);
            return 0;
        }
        case WM_COMMAND: {
            auto* data = reinterpret_cast<GraphData*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            if (!data) {
                break;
            }
            int id = LOWORD(wparam);
            if (id == kGraphToggleSectorsId) {
                data->sector_mode = !data->sector_mode;
                if (data->sector_mode) {
                    data->sector_count = ReadSectorCountFromEdit(data);
                }
                UpdateGraphControls(data);
                InvalidateRect(hwnd, nullptr, TRUE);
                return 0;
            }
            if (id == kGraphSectorApplyId) {
                data->sector_count = ReadSectorCountFromEdit(data);
                data->sector_mode = true;
                UpdateGraphControls(data);
                InvalidateRect(hwnd, nullptr, TRUE);
                return 0;
            }
            if (id == kGraphScopeComboId && HIWORD(wparam) == CBN_SELCHANGE) {
                int selected = static_cast<int>(SendMessageW(data->scope_combo, CB_GETCURSEL, 0, 0));
                data->scope = std::max(0, std::min(selected, 2));
                data->sector_count = ClampSectorCount(data->sector_count, VisibleGraphDayCount(data));
                std::wostringstream sectors;
                sectors << data->sector_count;
                SetWindowTextW(data->sector_edit, sectors.str().c_str());
                UpdateGraphControls(data);
                InvalidateRect(hwnd, nullptr, TRUE);
                return 0;
            }
            break;
        }
        case WM_PAINT: {
            auto* data = reinterpret_cast<GraphData*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc{};
            GetClientRect(hwnd, &rc);

            HBRUSH bg = CreateSolidBrush(RGB(12, 15, 28));
            FillRect(hdc, &rc, bg);
            DeleteObject(bg);

            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, RGB(245, 232, 190));
            SelectObject(hdc, g_font_title);
            RECT title{24, 14, rc.right - 24, 50};
            DrawTextW(hdc, data ? data->title.c_str() : L"PnL график", -1, &title, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

            std::vector<CurvePoint> visible_points = FilterCurvePoints(data);
            RECT full_plot{24, 100, rc.right - 24, rc.bottom - 24};
            if (full_plot.right <= full_plot.left || full_plot.bottom <= full_plot.top || !data || visible_points.empty()) {
                SetTextColor(hdc, RGB(235, 241, 255));
                RECT empty{24, 80, rc.right - 24, rc.bottom - 24};
                DrawTextW(hdc, L"Нет данных для выбранного периода.", -1, &empty, DT_LEFT | DT_TOP);
                EndPaint(hwnd, &ps);
                return 0;
            }

            {
                if (!data->sector_mode) {
                    DrawPnlPanel(hdc, visible_points, data->scope == 0 ? L"Общий PnL" : (data->scope == 1 ? L"PnL In-sample" : L"PnL OOS"), full_plot, data->scope == 0);
                    EndPaint(hwnd, &ps);
                    return 0;
                }

                data->sector_count = ClampSectorCount(data->sector_count, VisibleGraphDayCount(data));
                std::vector<std::vector<CurvePoint>> sectors = SplitCurveIntoDaySectors(visible_points, data->sector_count);
                int count = static_cast<int>(sectors.size());
                int cols = count <= 3 ? 1 : (count <= 8 ? 2 : 3);
                int rows = (count + cols - 1) / cols;
                int gap_x = 14;
                int gap_y = 16;
                int panel_w = (full_plot.right - full_plot.left - gap_x * (cols - 1)) / cols;
                int panel_h = (full_plot.bottom - full_plot.top - gap_y * (rows - 1)) / rows;

                for (int i = 0; i < count; ++i) {
                    int col = i % cols;
                    int row = i / cols;
                    RECT panel{
                        full_plot.left + col * (panel_w + gap_x),
                        full_plot.top + row * (panel_h + gap_y),
                        full_plot.left + col * (panel_w + gap_x) + panel_w,
                        full_plot.top + row * (panel_h + gap_y) + panel_h};
                    std::wostringstream label;
                    label << L"Сектор " << (i + 1) << L"/" << count;
                    DrawPnlPanel(hdc, sectors[static_cast<size_t>(i)], label.str(), panel, false);
                }
                EndPaint(hwnd, &ps);
                return 0;
            }

            std::vector<CurvePoint> in_points;
            std::vector<CurvePoint> oos_points;
            for (const auto& point : data->points) {
                if (point.period == L"IN") {
                    in_points.push_back(point);
                } else {
                    oos_points.push_back(point);
                }
            }

            HPEN grid_pen = CreatePen(PS_SOLID, 1, RGB(58, 66, 94));
            HPEN axis_pen = CreatePen(PS_SOLID, 1, RGB(170, 180, 210));
            HPEN line_pen = CreatePen(PS_SOLID, 2, RGB(90, 210, 150));

            auto draw_panel = [&](const std::vector<CurvePoint>& points, const wchar_t* label, RECT plot) {
                HBRUSH plot_brush = CreateSolidBrush(RGB(18, 22, 38));
                FillRect(hdc, &plot, plot_brush);
                DeleteObject(plot_brush);

                SetTextColor(hdc, RGB(230, 178, 79));
                SelectObject(hdc, g_font_bold);
                TextOutW(hdc, plot.left + 8, plot.top + 6, label, static_cast<int>(wcslen(label)));

                if (points.empty()) {
                    SetTextColor(hdc, RGB(235, 241, 255));
                    SelectObject(hdc, g_font);
                    TextOutW(hdc, plot.left + 8, plot.top + 32, L"Нет сделок.", 10);
                    SelectObject(hdc, GetStockObject(NULL_BRUSH));
                    SelectObject(hdc, axis_pen);
                    Rectangle(hdc, plot.left, plot.top, plot.right, plot.bottom);
                    return;
                }

                std::vector<double> cumulative_values;
                cumulative_values.reserve(points.size());
                double cumulative = 0.0;
                double min_y = 0.0;
                double max_y = 0.0;
                for (const auto& point : points) {
                    cumulative += point.pnl;
                    cumulative_values.push_back(cumulative);
                    min_y = std::min(min_y, cumulative);
                    max_y = std::max(max_y, cumulative);
                }
                if (max_y - min_y < 0.01) {
                    max_y += 1.0;
                    min_y -= 1.0;
                }

                SelectObject(hdc, grid_pen);
                for (int i = 0; i <= 4; ++i) {
                    int y = plot.top + (plot.bottom - plot.top) * i / 4;
                    MoveToEx(hdc, plot.left, y, nullptr);
                    LineTo(hdc, plot.right, y);
                }

                auto y_to_screen = [&](double value) {
                    double ratio = (value - min_y) / (max_y - min_y);
                    return plot.bottom - static_cast<int>(ratio * (plot.bottom - plot.top));
                };

                int zero_y = y_to_screen(0.0);
                SelectObject(hdc, axis_pen);
                MoveToEx(hdc, plot.left, zero_y, nullptr);
                LineTo(hdc, plot.right, zero_y);
                SelectObject(hdc, GetStockObject(NULL_BRUSH));
                Rectangle(hdc, plot.left, plot.top, plot.right, plot.bottom);

                std::vector<POINT> polyline;
                polyline.reserve(points.size());
                for (size_t i = 0; i < cumulative_values.size(); ++i) {
                    int x = plot.left;
                    if (cumulative_values.size() > 1) {
                        x += (plot.right - plot.left) * static_cast<int>(i) / static_cast<int>(cumulative_values.size() - 1);
                    }
                    polyline.push_back({x, y_to_screen(cumulative_values[i])});
                }
                SelectObject(hdc, line_pen);
                if (polyline.size() >= 2) {
                    Polyline(hdc, polyline.data(), static_cast<int>(polyline.size()));
                }

                SetTextColor(hdc, RGB(235, 241, 255));
                SelectObject(hdc, g_font);
                std::wostringstream info;
                info << L"Сделок: " << points.size()
                     << L"    Итог: $" << cumulative
                     << L"    Min: $" << min_y
                     << L"    Max: $" << max_y;
                RECT info_rect{plot.left + 8, plot.bottom - 26, plot.right - 8, plot.bottom - 4};
                DrawTextW(hdc, info.str().c_str(), -1, &info_rect, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

                TextOutW(hdc, plot.left, plot.bottom + 4, points.front().date.c_str(), static_cast<int>(points.front().date.size()));
                std::wstring last = points.back().date;
                SIZE size{};
                GetTextExtentPoint32W(hdc, last.c_str(), static_cast<int>(last.size()), &size);
                TextOutW(hdc, plot.right - size.cx, plot.bottom + 8, last.c_str(), static_cast<int>(last.size()));
            };

            int gap = 44;
            int panel_h = (full_plot.bottom - full_plot.top - gap) / 2;
            RECT in_plot{full_plot.left, full_plot.top, full_plot.right, full_plot.top + panel_h};
            RECT oos_plot{full_plot.left, full_plot.top + panel_h + gap, full_plot.right, full_plot.bottom};
            draw_panel(in_points, L"In-sample", in_plot);
            draw_panel(oos_points, L"OOS", oos_plot);

            DeleteObject(grid_pen);
            DeleteObject(axis_pen);
            DeleteObject(line_pen);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_DESTROY: {
            auto* data = reinterpret_cast<GraphData*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            delete data;
            return 0;
        }
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void EnsureGraphClassRegistered() {
    static bool registered = false;
    if (registered) {
        return;
    }
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = GraphWindowProc;
    wc.hInstance = g_instance;
    wc.hIcon = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = g_brush_window;
    wc.lpszClassName = L"TimePatternPnlGraphWindow";
    wc.hIconSm = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
    RegisterClassExW(&wc);
    registered = true;
}

void OpenPnlGraphForRow(size_t row_index) {
    if (row_index >= g_all_rows.size()) {
        return;
    }
    const auto& fields = g_all_rows[row_index].fields;
    if (fields.size() <= kResultColumnCount) {
        MessageBoxW(g_main, L"Для этой строки нет файла PnL-графика.", L"PnL график", MB_ICONINFORMATION);
        return;
    }

    std::wstring curve_path = fields[kResultColumnCount];
    std::vector<CurvePoint> points = LoadCurveCsv(curve_path);
    if (points.empty()) {
        MessageBoxW(g_main, L"Файл графика пустой или не найден.", L"PnL график", MB_ICONWARNING);
        return;
    }

    auto* data = new GraphData();
    std::wstring direction = fields.size() > 4 ? fields[4] : L"";
    if (direction == L"LONG") direction = L"рост";
    if (direction == L"SHORT") direction = L"падение";
    data->title = L"PnL: " + fields[0] + L" " + fields[2] + L" " + fields[3] + L" (" + direction + L")";
    data->points = std::move(points);

    EnsureGraphClassRegistered();
    HWND graph = CreateWindowExW(
        WS_EX_APPWINDOW,
        L"TimePatternPnlGraphWindow",
        data->title.c_str(),
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1120,
        760,
        g_main,
        nullptr,
        g_instance,
        data);
    if (!graph) {
        delete data;
        MessageBoxW(g_main, L"Не удалось открыть окно графика.", L"PnL график", MB_ICONERROR);
        return;
    }
    ShowWindow(graph, SW_SHOW);
    UpdateWindow(graph);
}

bool CreateDesktopShortcut(std::wstring* error_message) {
    HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    bool need_uninit = SUCCEEDED(init);
    if (FAILED(init) && init != RPC_E_CHANGED_MODE) {
        if (error_message) {
            *error_message = L"CoInitializeEx failed.";
        }
        return false;
    }

    IShellLinkW* link = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_IShellLinkW, reinterpret_cast<void**>(&link));
    if (FAILED(hr)) {
        if (need_uninit) {
            CoUninitialize();
        }
        if (error_message) {
            *error_message = L"Не удалось создать IShellLink.";
        }
        return false;
    }

    link->SetPath(g_exe_path.c_str());
    link->SetWorkingDirectory(g_exe_dir.c_str());
    link->SetIconLocation(g_exe_path.c_str(), 0);
    link->SetDescription(L"Time Pattern Lab");

    PWSTR desktop_raw = nullptr;
    hr = SHGetKnownFolderPath(FOLDERID_Desktop, 0, nullptr, &desktop_raw);
    if (FAILED(hr)) {
        link->Release();
        if (need_uninit) {
            CoUninitialize();
        }
        if (error_message) {
            *error_message = L"Не удалось получить путь рабочего стола.";
        }
        return false;
    }

    std::filesystem::path shortcut_path = std::filesystem::path(desktop_raw) / L"Time Pattern Lab.lnk";
    CoTaskMemFree(desktop_raw);

    IPersistFile* persist = nullptr;
    hr = link->QueryInterface(IID_IPersistFile, reinterpret_cast<void**>(&persist));
    if (SUCCEEDED(hr)) {
        hr = persist->Save(shortcut_path.wstring().c_str(), TRUE);
        persist->Release();
    }
    link->Release();

    if (need_uninit) {
        CoUninitialize();
    }

    if (FAILED(hr)) {
        if (error_message) {
            *error_message = L"Не удалось сохранить ярлык: " + shortcut_path.wstring();
        }
        return false;
    }
    return true;
}

void StartAnalysis() {
    if (g_running.exchange(true)) {
        return;
    }

    std::filesystem::create_directories(g_data_dir);
    std::wstring bridge_script = FindBridgeScript();
    if (bridge_script.empty()) {
        g_running = false;
        ReplaceLog(L"Python-мост не найден. Ожидался файл bridge\\mt5_time_pattern_bridge.py рядом с exe или в корне проекта.");
        return;
    }

    std::wstring settings_path = (std::filesystem::path(g_data_dir) / L"latest_settings.json").wstring();
    g_last_results_path = (std::filesystem::path(g_data_dir) / L"latest_results.csv").wstring();
    g_last_summary_path = (std::filesystem::path(g_data_dir) / L"latest_summary.txt").wstring();

    if (!WriteUtf8File(settings_path, BuildSettingsJson())) {
        g_running = false;
        ReplaceLog(L"Не удалось записать настройки анализа: " + settings_path);
        return;
    }

    ClearResults();
    g_all_rows.clear();
    EnableWindow(g_analyze, FALSE);
    EnableWindow(g_open_csv, FALSE);
    g_analysis_start_tick = GetTickCount64();
    UpdateProgressUi(0, L"Запуск Python-моста");
    ReplaceLog(L"Запущен анализ. Обычные таймфреймы загружаются из MT5 в кэш программы; TICK читается из локальных parquet-тиков read-only.\r\n");

    std::thread([bridge_script, settings_path]() {
        std::wostringstream command;
        command << L"py -3.14 -X utf8 "
                << L"\"" << bridge_script << L"\" analyze "
                << L"--settings \"" << settings_path << L"\" "
                << L"--results \"" << g_last_results_path << L"\" "
                << L"--summary \"" << g_last_summary_path << L"\"";

        ProcessResult result = RunProcessCapture(command.str(), g_exe_dir);
        auto* payload = new AnalysisPayload{result.exit_code, result.output};
        PostMessageW(g_main, WM_ANALYSIS_DONE, 0, reinterpret_cast<LPARAM>(payload));
    }).detach();
}

void FinishAnalysis(std::unique_ptr<AnalysisPayload> payload) {
    g_running = false;
    EnableWindow(g_analyze, TRUE);
    EnableWindow(g_open_csv, TRUE);
    UpdateProgressUi(payload->exit_code == 0 ? 100 : 0, payload->exit_code == 0 ? L"Готово" : L"Анализ остановлен");

    std::wstring summary = ReadUtf8File(g_last_summary_path);
    if (!summary.empty()) {
        ReplaceLog(summary + L"\r\n\r\nВывод Python:\r\n" + payload->output);
    } else {
        ReplaceLog(payload->output);
    }

    if (std::filesystem::exists(g_last_results_path)) {
        LoadResultsCsv(g_last_results_path);
    }

    if (payload->exit_code == 0) {
        AppendLog(L"\r\nСтатус: анализ завершен успешно.\r\n");
    } else if (payload->exit_code == 2) {
        AppendLog(L"\r\nСтатус: анализ завершен, но паттерны не найдены. Попробуй уменьшить минимум наблюдений или сменить источник/таймфрейм.\r\n");
    } else {
        AppendLog(L"\r\nСтатус: ошибка анализа. Проверь вывод Python выше.\r\n");
    }
}

HWND CreateLabel(HWND parent, const wchar_t* text, int x, int y, int w, int h) {
    HWND hwnd = CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE, x, y, w, h, parent, nullptr, g_instance, nullptr);
    SendMessageW(hwnd, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
    return hwnd;
}

HWND CreateEdit(HWND parent, int id, const wchar_t* text, DWORD extra_style = 0) {
    HWND hwnd = CreateWindowExW(
        WS_EX_CLIENTEDGE,
        L"EDIT",
        text,
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL | extra_style,
        0,
        0,
        100,
        24,
        parent,
        reinterpret_cast<HMENU>(static_cast<intptr_t>(id)),
        g_instance,
        nullptr);
    SendMessageW(hwnd, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    return hwnd;
}

HWND CreateButton(HWND parent, int id, const wchar_t* text) {
    HWND hwnd = CreateWindowExW(
        0,
        L"BUTTON",
        text,
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        0,
        0,
        100,
        30,
        parent,
        reinterpret_cast<HMENU>(static_cast<intptr_t>(id)),
        g_instance,
        nullptr);
    SendMessageW(hwnd, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
    return hwnd;
}

void InitResultsColumns() {
    const wchar_t* titles[] = {
        L"Символ", L"Источник", L"ТФ", L"Окно", L"Направление", L"ATR24", L"ADX",
        L"DI", L"Тело", L"Хвост", L"In %", L"Out %", L"EV In $", L"EV OOS $",
        L"Всего %", L"Сделки In", L"Сделки OOS", L"Движ. In %", L"Движ. Out %",
        L"PnL In $", L"PnL OOS $", L"Total OOS $", L"Оценка"};
    int widths[] = {76, 88, 44, 138, 102, 98, 104, 104, 112, 142, 58, 64, 76, 84, 68, 82, 92, 88, 100, 78, 86, 96, 74};

    for (int i = 0; i < static_cast<int>(std::size(titles)); ++i) {
        LVCOLUMNW col{};
        col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_SUBITEM;
        col.pszText = const_cast<LPWSTR>(titles[i]);
        col.cx = widths[i];
        col.iSubItem = i;
        ListView_InsertColumn(g_results, i, &col);
    }
}

void CreateControls(HWND hwnd) {
    g_source = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 100, 180, hwnd, reinterpret_cast<HMENU>(IDC_SOURCE), g_instance, nullptr);
    SendMessageW(g_source, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    SendMessageW(g_source, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Авто: MT5, TICK из архива"));
    SendMessageW(g_source, CB_SETCURSEL, 0, 0);

    g_analysis_mode = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 100, 160, hwnd, reinterpret_cast<HMENU>(IDC_ANALYSIS_MODE), g_instance, nullptr);
    SendMessageW(g_analysis_mode, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    SendMessageW(g_analysis_mode, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Временные окна"));
    SendMessageW(g_analysis_mode, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Локальные N-bar"));
    SendMessageW(g_analysis_mode, CB_SETCURSEL, 0, 0);

    g_timeframe = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 100, 260, hwnd, reinterpret_cast<HMENU>(IDC_TIMEFRAME), g_instance, nullptr);
    SendMessageW(g_timeframe, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    for (const wchar_t* tf : {L"TICK", L"M1", L"M2", L"M5", L"M15", L"M30", L"H1", L"H4", L"D1"}) {
        SendMessageW(g_timeframe, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(tf));
    }
    SendMessageW(g_timeframe, CB_SETCURSEL, 6, 0);

    g_margin = CreateEdit(hwnd, IDC_MARGIN, L"50");
    g_leverage = CreateEdit(hwnd, IDC_LEVERAGE, L"100");
    g_split_in = CreateEdit(hwnd, IDC_SPLIT_IN, L"60");
    g_split_out = CreateEdit(hwnd, IDC_SPLIT_OUT, L"40");
    g_local_min = CreateEdit(hwnd, IDC_LOCAL_MIN, L"2");
    g_local_max = CreateEdit(hwnd, IDC_LOCAL_MAX, L"5");
    g_local_horizon = CreateEdit(hwnd, IDC_LOCAL_HORIZON, L"1");
    g_local_horizon_max = CreateEdit(hwnd, IDC_LOCAL_HORIZON_MAX, L"3");
    g_tick_path = CreateEdit(hwnd, IDC_TICK_PATH, kDefaultTickPath);
    g_symbols = CreateEdit(hwnd, IDC_SYMBOLS, kDefaultSymbols, ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL);

    g_analyze = CreateButton(hwnd, IDC_ANALYZE, L"Запустить анализ");
    g_open_csv = CreateButton(hwnd, IDC_OPEN_CSV, L"Открыть CSV");
    g_shortcut = CreateButton(hwnd, IDC_SHORTCUT, L"Создать ярлык");
    EnableWindow(g_open_csv, FALSE);

    g_results = CreateWindowExW(
        WS_EX_CLIENTEDGE,
        WC_LISTVIEWW,
        L"",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS,
        0,
        0,
        100,
        100,
        hwnd,
        reinterpret_cast<HMENU>(IDC_RESULTS),
        g_instance,
        nullptr);
    SendMessageW(g_results, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    ListView_SetExtendedListViewStyle(g_results, LVS_EX_FULLROWSELECT | LVS_EX_GRIDLINES | LVS_EX_DOUBLEBUFFER);
    ListView_SetBkColor(g_results, RGB(18, 22, 38));
    ListView_SetTextBkColor(g_results, RGB(18, 22, 38));
    ListView_SetTextColor(g_results, RGB(235, 241, 255));
    InitResultsColumns();

    g_log = CreateWindowExW(
        WS_EX_CLIENTEDGE,
        L"EDIT",
        L"Готово к запуску. Выберите таймфрейм и источник данных, затем запустите анализ.\r\n",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL,
        0,
        0,
        100,
        100,
        hwnd,
        reinterpret_cast<HMENU>(IDC_LOG),
        g_instance,
        nullptr);
    SendMessageW(g_log, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);

    g_progress_text = CreateWindowExW(
        0,
        L"STATIC",
        L"Прогресс: ожидание запуска",
        WS_CHILD | WS_VISIBLE,
        0,
        0,
        100,
        22,
        hwnd,
        reinterpret_cast<HMENU>(static_cast<intptr_t>(IDC_PROGRESS_TEXT)),
        g_instance,
        nullptr);
    SendMessageW(g_progress_text, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);

    g_progress = CreateWindowExW(
        0,
        PROGRESS_CLASSW,
        L"",
        WS_CHILD | WS_VISIBLE,
        0,
        0,
        100,
        18,
        hwnd,
        reinterpret_cast<HMENU>(static_cast<intptr_t>(IDC_PROGRESS)),
        g_instance,
        nullptr);
    SendMessageW(g_progress, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
    SendMessageW(g_progress, PBM_SETPOS, 0, 0);
}

void LayoutControls(HWND hwnd) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    int width = rc.right - rc.left;
    int height = rc.bottom - rc.top;

    int pad = 18;
    int top = 118;
    int left_w = 360;
    int label_h = 20;
    int edit_h = 27;
    int x = pad;
    int y = top;

    auto move = [](HWND control, int x, int y, int w, int h) {
        MoveWindow(control, x, y, w, h, TRUE);
    };

    static HWND labels[15]{};
    if (!labels[0]) {
        labels[0] = CreateLabel(hwnd, L"Источник данных", 0, 0, 130, label_h);
        labels[1] = CreateLabel(hwnd, L"Режим анализа", 0, 0, 130, label_h);
        labels[2] = CreateLabel(hwnd, L"Маржа, $", 0, 0, 100, label_h);
        labels[3] = CreateLabel(hwnd, L"Плечо", 0, 0, 100, label_h);
        labels[4] = CreateLabel(hwnd, L"In-sample, %", 0, 0, 120, label_h);
        labels[5] = CreateLabel(hwnd, L"OOS, %", 0, 0, 100, label_h);
        labels[6] = CreateLabel(hwnd, L"Макс. окно: 24 ч", 0, 0, 160, label_h);
        labels[7] = CreateLabel(hwnd, L"Папка с parquet-тиками", 0, 0, 190, label_h);
        labels[8] = CreateLabel(hwnd, L"Инструменты", 0, 0, 120, label_h);
        labels[9] = CreateLabel(hwnd, L"Журнал и сводка", 0, 0, 160, label_h);
        labels[10] = CreateLabel(hwnd, L"Таймфрейм", 0, 0, 100, label_h);
        labels[11] = CreateLabel(hwnd, L"N мин", 0, 0, 100, label_h);
        labels[12] = CreateLabel(hwnd, L"N макс", 0, 0, 100, label_h);
        labels[13] = CreateLabel(hwnd, L"Гор. мин", 0, 0, 100, label_h);
        labels[14] = CreateLabel(hwnd, L"Гор. макс", 0, 0, 100, label_h);
    }

    move(labels[0], x, y, 150, label_h);
    move(g_source, x, y + 22, left_w, 140);
    y += 54;

    move(labels[1], x, y, 150, label_h);
    move(g_analysis_mode, x, y + 22, left_w, 120);
    y += 54;

    move(labels[10], x, y, 110, label_h);
    move(g_timeframe, x, y + 22, 110, 240);
    move(labels[2], x + 140, y, 90, label_h);
    move(g_margin, x + 140, y + 22, 80, edit_h);
    move(labels[3], x + 236, y, 80, label_h);
    move(g_leverage, x + 236, y + 22, 80, edit_h);
    y += 58;

    move(labels[4], x, y, 120, label_h);
    move(g_split_in, x, y + 22, 90, edit_h);
    move(labels[5], x + 120, y, 100, label_h);
    move(g_split_out, x + 120, y + 22, 90, edit_h);
    y += 58;

    move(labels[11], x, y, 78, label_h);
    move(g_local_min, x, y + 22, 62, edit_h);
    move(labels[12], x + 80, y, 82, label_h);
    move(g_local_max, x + 80, y + 22, 62, edit_h);
    move(labels[13], x + 160, y, 88, label_h);
    move(g_local_horizon, x + 160, y + 22, 62, edit_h);
    move(labels[14], x + 250, y, 96, label_h);
    move(g_local_horizon_max, x + 250, y + 22, 62, edit_h);
    y += 56;

    move(labels[6], x, y, left_w, label_h);
    y += 26;

    move(labels[7], x, y, left_w, label_h);
    move(g_tick_path, x, y + 22, left_w, edit_h);
    y += 56;

    move(labels[8], x, y, left_w, label_h);
    move(g_symbols, x, y + 22, left_w, 58);
    y += 92;

    move(g_analyze, x, y, left_w, 34);
    y += 42;
    int half_button_w = (left_w - 10) / 2;
    move(g_open_csv, x, y, half_button_w, 34);
    move(g_shortcut, x + half_button_w + 10, y, half_button_w, 34);

    int right_x = left_w + pad * 2;
    int right_w = std::max(420, width - right_x - pad);
    int log_h = 190;
    int progress_h = 44;
    int list_top = top;
    int list_h = std::max(220, height - list_top - log_h - progress_h - pad * 3);

    move(g_results, right_x, list_top, right_w, list_h);
    int progress_top = list_top + list_h + 8;
    move(g_progress_text, right_x, progress_top, right_w, 20);
    move(g_progress, right_x, progress_top + 23, right_w, 16);
    move(labels[9], right_x, progress_top + progress_h + 6, 180, label_h);
    move(g_log, right_x, progress_top + progress_h + 30, right_w, log_h);
}

void PaintBackground(HWND hwnd) {
    PAINTSTRUCT ps{};
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT rc{};
    GetClientRect(hwnd, &rc);

    HBRUSH bg = CreateSolidBrush(RGB(11, 13, 26));
    FillRect(hdc, &rc, bg);
    DeleteObject(bg);

    RECT top{0, 0, rc.right, 96};
    HBRUSH top_brush = CreateSolidBrush(RGB(31, 18, 70));
    FillRect(hdc, &top, top_brush);
    DeleteObject(top_brush);

    RECT line{0, 96, rc.right, 99};
    HBRUSH line_brush = CreateSolidBrush(RGB(220, 171, 74));
    FillRect(hdc, &line, line_brush);
    DeleteObject(line_brush);

    HICON icon = static_cast<HICON>(LoadImageW(g_instance, MAKEINTRESOURCEW(IDI_APPICON), IMAGE_ICON, 64, 64, LR_DEFAULTCOLOR));
    if (icon) {
        DrawIconEx(hdc, 22, 16, icon, 64, 64, 0, nullptr, DI_NORMAL);
        DestroyIcon(icon);
    }

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(255, 240, 197));
    SelectObject(hdc, g_font_title);
    RECT title{104, 18, rc.right - 20, 52};
    DrawTextW(hdc, L"Time Pattern Lab", -1, &title, DT_LEFT | DT_SINGLELINE | DT_VCENTER);

    SetTextColor(hdc, RGB(199, 221, 255));
    SelectObject(hdc, g_font);
    RECT subtitle{106, 56, rc.right - 20, 82};
    DrawTextW(
        hdc,
        L"MT5 IC Markets + локальная история тиков, настраиваемый split in-sample / OOS, расчет PnL и EV",
        -1,
        &subtitle,
        DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

    EndPaint(hwnd, &ps);
}

LRESULT HandleColorMessage(WPARAM wparam, LPARAM lparam, bool is_edit) {
    HDC hdc = reinterpret_cast<HDC>(wparam);
    HWND control = reinterpret_cast<HWND>(lparam);
    SetBkMode(hdc, TRANSPARENT);
    if (is_edit || control == g_log) {
        SetTextColor(hdc, RGB(236, 242, 255));
        SetBkColor(hdc, RGB(20, 24, 42));
        return reinterpret_cast<LRESULT>(g_brush_edit);
    }
    SetTextColor(hdc, RGB(220, 230, 255));
    return reinterpret_cast<LRESULT>(g_brush_window);
}

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE:
            CreateControls(hwnd);
            return 0;

        case WM_SIZE:
            LayoutControls(hwnd);
            InvalidateRect(hwnd, nullptr, TRUE);
            return 0;

        case WM_PAINT:
            PaintBackground(hwnd);
            return 0;

        case WM_CTLCOLORSTATIC:
            return HandleColorMessage(wparam, lparam, false);

        case WM_CTLCOLOREDIT:
            return HandleColorMessage(wparam, lparam, true);

        case WM_CTLCOLORLISTBOX:
            return HandleColorMessage(wparam, lparam, true);

        case WM_COMMAND:
            switch (LOWORD(wparam)) {
                case IDC_ANALYZE:
                    StartAnalysis();
                    return 0;
                case IDC_OPEN_CSV:
                    if (!g_last_results_path.empty() && std::filesystem::exists(g_last_results_path)) {
                        ShellExecuteW(hwnd, L"open", g_last_results_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    }
                    return 0;
                case IDC_SHORTCUT: {
                    std::wstring error;
                    if (CreateDesktopShortcut(&error)) {
                        AppendLog(L"\r\nЯрлык создан на рабочем столе: Time Pattern Lab.lnk\r\n");
                    } else {
                        AppendLog(L"\r\nНе удалось создать ярлык: " + error + L"\r\n");
                    }
                    return 0;
                }
                default:
                    break;
            }
            break;

        case WM_NOTIFY:
            if (reinterpret_cast<NMHDR*>(lparam)->idFrom == IDC_RESULTS && reinterpret_cast<NMHDR*>(lparam)->code == LVN_COLUMNCLICK) {
                auto* info = reinterpret_cast<NMLISTVIEW*>(lparam);
                SortResultsByColumn(info->iSubItem);
                return 0;
            }
            if (reinterpret_cast<NMHDR*>(lparam)->idFrom == IDC_RESULTS && reinterpret_cast<NMHDR*>(lparam)->code == NM_DBLCLK) {
                int selected = ListView_GetNextItem(g_results, -1, LVNI_SELECTED);
                if (selected >= 0) {
                    LVITEMW item{};
                    item.mask = LVIF_PARAM;
                    item.iItem = selected;
                    if (ListView_GetItem(g_results, &item)) {
                        OpenPnlGraphForRow(static_cast<size_t>(item.lParam));
                    }
                }
                return 0;
            }
            break;

        case WM_ANALYSIS_DONE: {
            std::unique_ptr<AnalysisPayload> payload(reinterpret_cast<AnalysisPayload*>(lparam));
            FinishAnalysis(std::move(payload));
            return 0;
        }

        case WM_ANALYSIS_PROGRESS: {
            std::unique_ptr<ProgressPayload> payload(reinterpret_cast<ProgressPayload*>(lparam));
            UpdateProgressUi(payload->percent, payload->message);
            return 0;
        }

        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;

        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void InitGlobals() {
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    g_exe_path = path;
    g_exe_dir = ParentPath(g_exe_path);
    g_data_dir = (std::filesystem::path(g_exe_dir) / L"data").wstring();
}

void InitFonts() {
    g_font = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_font_bold = CreateFontW(-16, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_font_title = CreateFontW(-30, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_brush_window = CreateSolidBrush(RGB(11, 13, 26));
    g_brush_panel = CreateSolidBrush(RGB(18, 22, 38));
    g_brush_edit = CreateSolidBrush(RGB(20, 24, 42));
}

void Cleanup() {
    if (g_font) DeleteObject(g_font);
    if (g_font_bold) DeleteObject(g_font_bold);
    if (g_font_title) DeleteObject(g_font_title);
    if (g_brush_window) DeleteObject(g_brush_window);
    if (g_brush_panel) DeleteObject(g_brush_panel);
    if (g_brush_edit) DeleteObject(g_brush_edit);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int nCmdShow) {
    g_instance = hInstance;
    InitGlobals();
    InitFonts();

    INITCOMMONCONTROLSEX icc{};
    icc.dwSize = sizeof(icc);
    icc.dwICC = ICC_LISTVIEW_CLASSES | ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS;
    InitCommonControlsEx(&icc);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = hInstance;
    wc.hIcon = LoadIconW(hInstance, MAKEINTRESOURCEW(IDI_APPICON));
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = g_brush_window;
    wc.lpszClassName = L"TimePatternLabWindow";
    wc.hIconSm = LoadIconW(hInstance, MAKEINTRESOURCEW(IDI_APPICON));
    RegisterClassExW(&wc);

    g_main = CreateWindowExW(
        0,
        wc.lpszClassName,
        L"Time Pattern Lab",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1280,
        820,
        nullptr,
        nullptr,
        hInstance,
        nullptr);

    if (!g_main) {
        Cleanup();
        return 1;
    }

    ShowWindow(g_main, nCmdShow);
    UpdateWindow(g_main);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    Cleanup();
    return static_cast<int>(msg.wParam);
}
