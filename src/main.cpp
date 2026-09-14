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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

#include "resource.h"
#include "filter_expression.h"

#pragma comment(lib, "Comctl32.lib")
#pragma comment(lib, "Ole32.lib")
#pragma comment(lib, "Shell32.lib")
#pragma comment(lib, "Uuid.lib")

namespace {

constexpr UINT WM_ANALYSIS_DONE = WM_APP + 1;
constexpr UINT WM_ANALYSIS_PROGRESS = WM_APP + 2;
constexpr UINT WM_TOOL_DONE = WM_APP + 3;
constexpr UINT WM_AUTOTRADE_DONE = WM_APP + 4;
constexpr UINT WM_LAYOUT_FILTERS = WM_APP + 5;
constexpr size_t kResultColumnCount = 36;
constexpr int kGraphToggleSectorsId = 2001;
constexpr int kGraphSectorLabelId = 2002;
constexpr int kGraphSectorEditId = 2003;
constexpr int kGraphSectorApplyId = 2004;
constexpr int kGraphScopeLabelId = 2005;
constexpr int kGraphScopeComboId = 2006;
constexpr int kMaxGraphSectors = 12;
constexpr int kInlineFilterEditBaseId = 7200;
constexpr int kInlineFilterHeight = 26;

enum ControlId {
    IDC_SOURCE = 1001,
    IDC_ANALYSIS_MODE,
    IDC_TIMEFRAME,
    IDC_GLOBAL_TIMEFRAMES,
    IDC_MARGIN,
    IDC_LEVERAGE,
    IDC_SPLIT_IN,
    IDC_SPLIT_OUT,
    IDC_RISK_PER_TRADE,
    IDC_MAX_DAILY_LOSS,
    IDC_MAX_OPEN_POSITIONS,
    IDC_LOCAL_MIN,
    IDC_LOCAL_MAX,
    IDC_LOCAL_HORIZON,
    IDC_LOCAL_HORIZON_MAX,
    IDC_TICK_PATH,
    IDC_SYMBOLS,
    IDC_ANALYZE,
    IDC_OPEN_CSV,
    IDC_SHORTCUT,
    IDC_SYMBOL_PICKER,
    IDC_ADD_BASKET,
    IDC_OPEN_BASKET,
    IDC_AUTOTRADE,
    IDC_FILTERS,
    IDC_RESULTS,
    IDC_LOG,
    IDC_PROGRESS,
    IDC_PROGRESS_TEXT,
    IDC_EV_REPORT,
    IDC_HISTORY,
};

const wchar_t* kDefaultSymbols =
    L"EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD, NZDUSD, XAUUSD, BTCUSD";

const wchar_t* kAvailableSymbols =
    L"EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD, NZDUSD, "
    L"EURGBP, EURJPY, EURCHF, EURCAD, EURAUD, EURNZD, "
    L"GBPJPY, GBPCHF, GBPCAD, GBPAUD, GBPNZD, "
    L"CHFJPY, CADJPY, AUDJPY, NZDJPY, AUDCAD, AUDCHF, AUDNZD, NZDCAD, NZDCHF, CADCHF, "
    L"XAUUSD, XAGUSD, BTCUSD, ETHUSD";

const wchar_t* kDefaultTickPath =
    L"C:\\Users\\User\\source\\repos\\PairsAnalysisApplication\\MainApplication\\bin\\Release\\net8.0-windows\\tick_store_v2";

HINSTANCE g_instance = nullptr;
HWND g_main = nullptr;
HWND g_ev_report = nullptr;
HWND g_source = nullptr;
HWND g_analysis_mode = nullptr;
struct ResearchMode { const wchar_t* key; const wchar_t* label; };
const ResearchMode kResearchModes[] = {
    {L"time_windows", L"Временные окна"},
    {L"weekday_time_windows", L"День недели и время"},
    {L"local_nbar", L"Локальные N-bar"},
    {L"streak_reversal", L"Серии свечей"},
    {L"level_structure", L"Уровни: структура и ретест"},
    {L"cross_asset_lead_lag", L"Межрыночное наследование"},
    {L"pattern_search", L"Поиск паттернов (без SL/TP)"},
    {L"flag_patterns", L"Флаги (без SL/TP)"},
    {L"sharp_sweeps", L"Резкие выносы (без SL/TP)"},
    {L"level_acceptance", L"Принятие/возврат уровня (без SL/TP)"},
    {L"context_patterns", L"Касания и сжатие (без SL/TP)"},
    {L"ev_patterns", L"Паттерны по EV (без SL/TP)"},
    {L"trend_reversal", L"Развороты после тренда (база H1)"},
    {L"mtf_reversal", L"H1/M15: старший и младший (база M15)"},
    {L"trend_following", L"Следование по тренду (без SL/TP)"},
};
std::vector<int> g_selected_modes{11};
HWND g_mode_picker = nullptr;
constexpr int kScoreHelpId = 7300;
HWND g_score_help = nullptr;
HWND g_timeframe = nullptr;
HWND g_global_timeframes = nullptr;
HWND g_margin = nullptr;
HWND g_leverage = nullptr;
HWND g_split_in = nullptr;
HWND g_split_out = nullptr;
HWND g_risk_per_trade = nullptr;
HWND g_max_daily_loss = nullptr;
HWND g_max_open_positions = nullptr;
HWND g_local_min = nullptr;
HWND g_local_max = nullptr;
HWND g_local_horizon = nullptr;
HWND g_local_horizon_max = nullptr;
HWND g_tick_path = nullptr;
HWND g_symbols = nullptr;
HWND g_analyze = nullptr;
HWND g_open_csv = nullptr;
HWND g_shortcut = nullptr;
HWND g_history = nullptr;
HWND g_history_window = nullptr;
HWND g_history_list = nullptr;
std::vector<std::filesystem::path> g_history_paths;
std::filesystem::path g_viewed_run;
HWND g_symbol_picker = nullptr;
HWND g_add_basket = nullptr;
HWND g_open_basket = nullptr;
HWND g_autotrade = nullptr;
HWND g_filters = nullptr;
HWND g_results = nullptr;
HWND g_log = nullptr;
HWND g_progress = nullptr;
HWND g_progress_text = nullptr;
HWND g_basket_window = nullptr;
HWND g_basket_list = nullptr;
HWND g_filter_window = nullptr;
HWND g_autotrade_window = nullptr;
HWND g_autotrade_list = nullptr;
HWND g_autotrade_status = nullptr;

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
std::wstring g_last_settings_path;
std::wstring g_basket_path;
std::wstring g_autotrade_status_path;
std::wstring g_autotrade_pnl_path;
std::atomic_bool g_running{false};
std::atomic_bool g_autotrade_cycle_running{false};
bool g_autotrade_mode = false;
int g_sort_column = -1;
bool g_sort_ascending = true;
ULONGLONG g_analysis_start_tick = 0;
ULONGLONG g_autotrade_start_tick = 0;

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
std::vector<ResultRow> g_basket_rows;
std::vector<std::wstring> g_result_headers;
std::vector<std::wstring> g_result_filters;
std::vector<HWND> g_filter_edits;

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

struct ToolPayload {
    DWORD exit_code = 1;
    std::wstring title;
    std::wstring output;
    std::wstring run_dir;
};

struct AutotradePayload {
    DWORD exit_code = 1;
    std::wstring output;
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
    std::filesystem::path target(path);
    std::filesystem::path temporary = target;
    temporary += L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(GetCurrentThreadId());
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    if (!file) {
        return false;
    }
    std::string bytes = WideToUtf8(text);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    bool written = file.good();
    file.close();
    if (!written || !MoveFileExW(temporary.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return false;
    }
    return true;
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
    wchar_t* end = nullptr;
    double parsed = wcstod(value.c_str(), &end);
    if (end == value.c_str() || *end != L'\0' || !std::isfinite(parsed)) {
        value = fallback;
    }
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
    bool global_timeframes = g_global_timeframes && SendMessageW(g_global_timeframes, BM_GETCHECK, 0, 0) == BST_CHECKED;
    std::wstring data_source = (timeframe == L"TICK") ? L"ticks" : L"mt5";
    const auto& analysis_mode = kResearchModes[g_selected_modes.front()].key;
    json << L"  \"analysis_mode\": \"" << analysis_mode << L"\",\n";
    json << L"  \"analysis_modes\": [";
    for (size_t i = 0; i < g_selected_modes.size(); ++i) {
        if (i) json << L", ";
        json << L"\"" << kResearchModes[g_selected_modes[i]].key << L"\"";
    }
    json << L"],\n";
    json << L"  \"timeframe\": \"" << JsonEscape(timeframe) << L"\",\n";
    json << L"  \"global_timeframes\": " << (global_timeframes ? L"true" : L"false") << L",\n";
    json << L"  \"timeframes\": [";
    if (global_timeframes) {
        const wchar_t* all_timeframes[] = {L"TICK", L"M1", L"M2", L"M5", L"M15", L"M30", L"H1", L"H4", L"D1"};
        for (size_t i = 0; i < std::size(all_timeframes); ++i) {
            if (i) {
                json << L", ";
            }
            json << L"\"" << JsonEscape(all_timeframes[i]) << L"\"";
        }
    } else {
        json << L"\"" << JsonEscape(timeframe) << L"\"";
    }
    json << L"],\n";
    json << L"  \"source\": \"" << JsonEscape(data_source) << L"\",\n";
    json << L"  \"tick_store_path\": \"" << JsonEscape(GetWindowTextString(g_tick_path)) << L"\",\n";
    json << L"  \"margin_usd\": " << NumberTextOrDefault(g_margin, L"50") << L",\n";
    json << L"  \"leverage\": " << NumberTextOrDefault(g_leverage, L"100") << L",\n";
    json << L"  \"split_in_sample_pct\": " << NumberTextOrDefault(g_split_in, L"60") << L",\n";
    json << L"  \"split_out_sample_pct\": " << NumberTextOrDefault(g_split_out, L"40") << L",\n";
    json << L"  \"risk_per_trade_pct\": " << NumberTextOrDefault(g_risk_per_trade, L"0.5") << L",\n";
    json << L"  \"max_daily_loss_pct\": " << NumberTextOrDefault(g_max_daily_loss, L"2") << L",\n";
    json << L"  \"max_total_risk_pct\": 2,\n";
    json << L"  \"max_open_positions\": " << NumberTextOrDefault(g_max_open_positions, L"5") << L",\n";
    json << L"  \"max_positions_per_symbol\": 1,\n";
    json << L"  \"max_entry_spread_bps\": 10,\n";
    json << L"  \"commission_per_lot_usd\": 7,\n";
    json << L"  \"lot_notional_usd\": 100000,\n";
    json << L"  \"backtest_spread_bps\": 0.8,\n";
    json << L"  \"backtest_slippage_bps\": 0.2,\n";
    json << L"  \"max_window_hours\": 24,\n";
    json << L"  \"local_min_bars\": " << NumberTextOrDefault(g_local_min, L"2") << L",\n";
    json << L"  \"local_max_bars\": " << NumberTextOrDefault(g_local_max, L"5") << L",\n";
    json << L"  \"local_horizon_min_bars\": " << NumberTextOrDefault(g_local_horizon, L"1") << L",\n";
    json << L"  \"local_horizon_max_bars\": " << NumberTextOrDefault(g_local_horizon_max, L"3") << L",\n";
    json << L"  \"local_horizon_bars\": " << NumberTextOrDefault(g_local_horizon_max, L"3") << L",\n";
    json << L"  \"level_zone_atr_mult\": 0.25,\n";
    json << L"  \"level_swing_bars\": 3,\n";
    json << L"  \"level_cluster_atr_mult\": 0.35,\n";
    json << L"  \"level_max_role_flips\": 1,\n";
    json << L"  \"cross_leader_lookback_min_bars\": 1,\n";
    json << L"  \"cross_leader_lookback_max_bars\": 3,\n";
    json << L"  \"cross_delay_min_bars\": 0,\n";
    json << L"  \"cross_delay_max_bars\": 2,\n";
    json << L"  \"cross_thresholds_atr\": [0.5, 1.0, 1.5],\n";
    json << L"  \"min_observations\": 20,\n";
    json << L"  \"min_in_sample_trades\": 30,\n";
    json << L"  \"min_oos_trades\": 0,\n";
    json << L"  \"min_oos_win_rate_pct\": 0,\n";
    json << L"  \"max_workers\": 0,\n";
    json << L"  \"result_selection\": \"profitable_all_samples\",\n";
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

const std::vector<std::wstring>& ResultHeaders() {
    static const std::vector<std::wstring> headers = {
        L"symbol", L"source", L"timeframe", L"window", L"direction",
        L"atr24_regime", L"adx_regime", L"di_bias", L"candle_shape", L"wick_profile",
        L"leader_symbol", L"leader_lookback_bars", L"leader_threshold_atr", L"lead_lag_delay_bars",
        L"in_rate", L"out_rate", L"ev_in_usd", L"ev_oos_usd", L"validation_rate", L"ev_validation_usd", L"all_rate",
        L"in_obs", L"out_obs", L"validation_obs", L"avg_move_in_pct", L"avg_move_out_pct",
        L"avg_pnl_in_usd", L"avg_pnl_out_usd", L"total_pnl_out_usd", L"score", L"profit_factor_oos",
        L"max_drawdown_oos_usd", L"oos_win_rate_ci_low", L"oos_win_rate_ci_high", L"stability_score", L"walk_forward_positive_pct",
        L"curve_file", L"analysis_mode", L"pattern_key", L"feature_suffix",
        L"horizon_bars", L"start_minute", L"duration_minutes", L"weekday",
        L"backtest_sl_atr", L"backtest_tp_atr", L"backtest_ev_usd",
        L"backtest_win_rate", L"backtest_trades", L"backtest_total_pnl_usd", L"backtest_test_ev_usd",
        L"backtest_test_win_rate", L"backtest_test_trades", L"backtest_ambiguous_trades",
        L"backtest_status", L"backtest_signature", L"backtest_validation_ev_usd",
        L"backtest_validation_win_rate", L"backtest_validation_trades", L"split_train_last_day",
        L"split_validation_last_day", L"data_first_time_ms", L"data_last_time_ms",
        L"strategy_schema_version", L"pattern_impulse_threshold", L"pattern_squeeze_threshold",
        L"pattern_wide_threshold", L"feature_atr_low_bound", L"feature_atr_high_bound",
        L"backtest_validation_avg_r", L"backtest_validation_positive_folds_pct",
        L"backtest_validation_worst_fold_r", L"backtest_walk_forward_positive_pct",
        L"backtest_walk_forward_worst_r", L"backtest_walk_forward_parameter_stability_pct",
        L"backtest_parameter_plateau_avg_r",
        L"backtest_parameter_plateau_positive_pct", L"backtest_test_avg_r",
        L"backtest_test_profit_factor", L"backtest_test_max_drawdown_r",
        L"backtest_test_effective_trades", L"backtest_test_block_ci_low",
        L"backtest_test_block_ci_high", L"backtest_test_positive_folds_pct",
        L"backtest_test_worst_fold_r", L"backtest_test_stress_avg_r", L"backtest_strength"};
    return headers;
}

const std::vector<std::wstring>& ResultColumnTitles() {
    static const std::vector<std::wstring> titles = {
        L"Символ", L"Источник", L"ТФ", L"Окно", L"Направление", L"ATR24", L"ADX",
        L"DI", L"Тело", L"Хвост", L"Лидер", L"Импульс, бар", L"Порог ATR", L"Задержка, бар", L"Hit Train %", L"Hit Test %", L"EV Train $", L"EV Test $",
        L"Hit Val %", L"EV Val $", L"Всего %", L"N Train", L"N Test", L"N Val",
        L"Движ. Train %", L"Движ. Test %", L"PnL Train $", L"PnL Test $", L"Total Test $", L"Score 0–100",
        L"PF Test", L"Просадка Test $", L"CI Test от %", L"CI Test до %", L"Стабильность %", L"Walk-forward + %"};
    return titles;
}

void EnsureResultHeaders() {
    const auto& fixed = ResultHeaders();
    if (g_result_headers.empty()) {
        g_result_headers = fixed;
        return;
    }
    for (const auto& header : fixed) {
        if (std::find(g_result_headers.begin(), g_result_headers.end(), header) == g_result_headers.end()) {
            g_result_headers.push_back(header);
        }
    }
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
    if (end == normalized.c_str() || *end != L'\0' || !std::isfinite(parsed)) {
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

bool MatchesFilterExpression(const std::wstring& value, const std::wstring& filter) {
    return result_filter::Matches(value, filter);
}

bool RowPassesFilters(const ResultRow& row) {
    if (g_result_filters.empty()) {
        return true;
    }
    for (size_t col = 0; col < std::min(g_result_filters.size(), static_cast<size_t>(kResultColumnCount)); ++col) {
        if (Trim(g_result_filters[col]).empty()) {
            continue;
        }
        std::wstring value = col < row.fields.size() ? row.fields[col] : L"";
        if (!MatchesFilterExpression(value, g_result_filters[col])) {
            return false;
        }
    }
    return true;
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
        } else if (fields[4] == L"BOTH") {
            fields[4] = L"Оба";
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
    SendMessageW(g_results, WM_SETREDRAW, FALSE, 0);
    ClearResults();
    int display_index = 0;
    for (size_t i = 0; i < g_all_rows.size(); ++i) {
        if (!RowPassesFilters(g_all_rows[i])) {
            continue;
        }
        InsertResultRow(display_index++, i);
    }
    SendMessageW(g_results, WM_SETREDRAW, TRUE, 0);
    InvalidateRect(g_results, nullptr, TRUE);
    RECT cards{396, 104, 4000, 176};
    InvalidateRect(g_main, &cards, FALSE);
}

void LayoutInlineFilters() {
    if (!g_main || !g_results || g_filter_edits.empty()) {
        return;
    }

    HWND header = ListView_GetHeader(g_results);
    if (!header) {
        return;
    }

    RECT list_rect{};
    GetWindowRect(g_results, &list_rect);
    MapWindowPoints(HWND_DESKTOP, g_main, reinterpret_cast<POINT*>(&list_rect), 2);
    int filter_top = list_rect.top - kInlineFilterHeight;

    for (size_t i = 0; i < g_filter_edits.size(); ++i) {
        HWND edit = g_filter_edits[i];
        RECT item_rect{};
        if (!edit || !Header_GetItemRect(header, static_cast<int>(i), &item_rect)) {
            if (edit) ShowWindow(edit, SW_HIDE);
            continue;
        }
        MapWindowPoints(header, g_main, reinterpret_cast<POINT*>(&item_rect), 2);
        int left = std::max(item_rect.left, list_rect.left);
        int right = std::min(item_rect.right, list_rect.right);
        if (right - left < 12) {
            ShowWindow(edit, SW_HIDE);
            continue;
        }
        MoveWindow(edit, left, filter_top, right - left - 1, kInlineFilterHeight - 2, TRUE);
        ShowWindow(edit, SW_SHOWNA);
    }
}

LRESULT CALLBACK ResultsSubclassProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR, DWORD_PTR) {
    if (msg == WM_HSCROLL || msg == WM_MOUSEWHEEL || msg == WM_SIZE) {
        PostMessageW(g_main, WM_LAYOUT_FILTERS, 0, 0);
    }
    return DefSubclassProc(hwnd, msg, wparam, lparam);
}

void SortResultsByColumn(int column) {
    if (column < 0 || column >= static_cast<int>(kResultColumnCount)) {
        return;
    }
    if (g_sort_column == column) {
        g_sort_ascending = !g_sort_ascending;
    } else {
        g_sort_column = column;
        g_sort_ascending = column < 14;
    }

    std::stable_sort(g_all_rows.begin(), g_all_rows.end(), [column](const ResultRow& a, const ResultRow& b) {
        std::wstring left = column < static_cast<int>(a.fields.size()) ? a.fields[column] : L"";
        std::wstring right = column < static_cast<int>(b.fields.size()) ? b.fields[column] : L"";
        int cmp = CompareFields(left, right);
        return g_sort_ascending ? (cmp < 0) : (cmp > 0);
    });
    HWND header = ListView_GetHeader(g_results);
    for (int i = 0; i < static_cast<int>(kResultColumnCount); ++i) {
        HDITEMW item{}; item.mask = HDI_FORMAT; Header_GetItem(header, i, &item);
        item.fmt &= ~(HDF_SORTUP | HDF_SORTDOWN);
        if (i == column) item.fmt |= g_sort_ascending ? HDF_SORTUP : HDF_SORTDOWN;
        Header_SetItem(header, i, &item);
    }
    DisplayResults();
}

void LoadResultsCsv(const std::wstring& path) {
    ClearResults();
    g_all_rows.clear();
    g_result_headers.clear();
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
            g_result_headers = ParseCsvLine(line);
            EnsureResultHeaders();
            continue;
        }
        ResultRow row;
        row.fields = ParseCsvLine(line);
        row.fields.resize(g_result_headers.size());
        g_all_rows.push_back(std::move(row));
    }
    EnsureResultHeaders();
    g_sort_column = -1;
    SortResultsByColumn(29); // Development score only; Test never determines initial ranking.
}

std::wstring FieldValue(const ResultRow& row, const std::wstring& name) {
    EnsureResultHeaders();
    for (size_t i = 0; i < g_result_headers.size(); ++i) {
        if (g_result_headers[i] == name) {
            return i < row.fields.size() ? row.fields[i] : L"";
        }
    }
    return {};
}

std::wstring RowSignature(const ResultRow& row) {
    std::vector<std::wstring> keys = {
        L"symbol", L"timeframe", L"window", L"direction", L"analysis_mode",
        L"pattern_key", L"feature_suffix", L"horizon_bars", L"start_minute", L"duration_minutes", L"weekday",
        L"leader_symbol", L"leader_lookback_bars", L"leader_threshold_atr", L"lead_lag_delay_bars"};
    std::wostringstream out;
    for (const auto& key : keys) {
        out << FieldValue(row, key) << L"|";
    }
    if (out.tellp() == 0) {
        for (const auto& field : row.fields) {
            out << field << L"|";
        }
    }
    return out.str();
}

bool BasketContains(const ResultRow& row) {
    std::wstring signature = RowSignature(row);
    return std::any_of(g_basket_rows.begin(), g_basket_rows.end(), [&](const ResultRow& existing) {
        return RowSignature(existing) == signature;
    });
}

std::wstring BasketJson() {
    EnsureResultHeaders();
    std::wostringstream json;
    json << L"{\n  \"candidates\": [\n";
    const auto& headers = ResultHeaders();
    for (size_t i = 0; i < g_basket_rows.size(); ++i) {
        if (i) {
            json << L",\n";
        }
        json << L"    {";
        const ResultRow& row = g_basket_rows[i];
        for (size_t col = 0; col < headers.size(); ++col) {
            if (col) {
                json << L", ";
            }
            std::wstring value = FieldValue(row, headers[col]);
            json << L"\"" << JsonEscape(headers[col]) << L"\": \"" << JsonEscape(value) << L"\"";
        }
        json << L"}";
    }
    json << L"\n  ]\n}\n";
    return json.str();
}

bool SaveBasket() {
    if (g_basket_path.empty()) {
        g_basket_path = (std::filesystem::path(g_data_dir) / L"basket.json").wstring();
    }
    return WriteUtf8File(g_basket_path, BasketJson());
}

void SkipJsonWhitespace(const std::wstring& text, size_t& pos) {
    while (pos < text.size() && iswspace(text[pos])) {
        ++pos;
    }
}

bool ParseJsonStringValue(const std::wstring& text, size_t& pos, std::wstring* out) {
    SkipJsonWhitespace(text, pos);
    if (pos >= text.size() || text[pos] != L'"') {
        return false;
    }
    ++pos;
    std::wstring value;
    while (pos < text.size()) {
        wchar_t ch = text[pos++];
        if (ch == L'"') {
            *out = value;
            return true;
        }
        if (ch == L'\\' && pos < text.size()) {
            wchar_t esc = text[pos++];
            switch (esc) {
                case L'"': value.push_back(L'"'); break;
                case L'\\': value.push_back(L'\\'); break;
                case L'/': value.push_back(L'/'); break;
                case L'b': value.push_back(L'\b'); break;
                case L'f': value.push_back(L'\f'); break;
                case L'n': value.push_back(L'\n'); break;
                case L'r': value.push_back(L'\r'); break;
                case L't': value.push_back(L'\t'); break;
                default: value.push_back(esc); break;
            }
        } else {
            value.push_back(ch);
        }
    }
    return false;
}

std::wstring ParseJsonScalarValue(const std::wstring& text, size_t& pos) {
    SkipJsonWhitespace(text, pos);
    if (pos < text.size() && text[pos] == L'"') {
        std::wstring value;
        ParseJsonStringValue(text, pos, &value);
        return value;
    }
    size_t start = pos;
    while (pos < text.size() && text[pos] != L',' && text[pos] != L'}' && text[pos] != L']') {
        ++pos;
    }
    std::wstring raw = Trim(text.substr(start, pos - start));
    return raw == L"null" ? L"" : raw;
}

std::vector<std::map<std::wstring, std::wstring>> ParseBasketCandidateObjects(const std::wstring& text) {
    std::vector<std::map<std::wstring, std::wstring>> objects;
    size_t pos = text.find(L"\"candidates\"");
    if (pos == std::wstring::npos) {
        return objects;
    }
    pos = text.find(L'[', pos);
    if (pos == std::wstring::npos) {
        return objects;
    }
    ++pos;
    while (pos < text.size()) {
        SkipJsonWhitespace(text, pos);
        if (pos >= text.size() || text[pos] == L']') {
            break;
        }
        if (text[pos] != L'{') {
            ++pos;
            continue;
        }
        ++pos;
        std::map<std::wstring, std::wstring> object;
        while (pos < text.size()) {
            SkipJsonWhitespace(text, pos);
            if (pos < text.size() && text[pos] == L'}') {
                ++pos;
                break;
            }
            std::wstring key;
            if (!ParseJsonStringValue(text, pos, &key)) {
                break;
            }
            SkipJsonWhitespace(text, pos);
            if (pos < text.size() && text[pos] == L':') {
                ++pos;
            }
            object[key] = ParseJsonScalarValue(text, pos);
            SkipJsonWhitespace(text, pos);
            if (pos < text.size() && text[pos] == L',') {
                ++pos;
            }
        }
        if (!object.empty()) {
            objects.push_back(std::move(object));
        }
        SkipJsonWhitespace(text, pos);
        if (pos < text.size() && text[pos] == L',') {
            ++pos;
        }
    }
    return objects;
}

void FillBasketList();

void LoadBasket() {
    EnsureResultHeaders();
    g_basket_rows.clear();
    if (g_basket_path.empty() || !std::filesystem::exists(g_basket_path)) {
        return;
    }
    std::wstring text = ReadUtf8File(g_basket_path);
    auto objects = ParseBasketCandidateObjects(text);
    const auto& headers = ResultHeaders();
    for (const auto& object : objects) {
        ResultRow row;
        row.fields.resize(g_result_headers.size());
        for (size_t i = 0; i < headers.size(); ++i) {
            auto found = object.find(headers[i]);
            if (found != object.end()) {
                auto destination = std::find(g_result_headers.begin(), g_result_headers.end(), headers[i]);
                if (destination != g_result_headers.end()) {
                    row.fields[static_cast<size_t>(std::distance(g_result_headers.begin(), destination))] = found->second;
                }
            }
        }
        if (!RowSignature(row).empty() && !BasketContains(row)) {
            g_basket_rows.push_back(std::move(row));
        }
    }
    if (g_basket_list) {
        FillBasketList();
    }
}

void AddCheckedResultsToBasket() {
    int added = 0;
    int checked = 0;
    int count = ListView_GetItemCount(g_results);
    auto add_index = [&](int item_index) {
        LVITEMW item{};
        item.mask = LVIF_PARAM;
        item.iItem = item_index;
        if (!ListView_GetItem(g_results, &item)) {
            return;
        }
        size_t source_index = static_cast<size_t>(item.lParam);
        if (source_index >= g_all_rows.size()) {
            return;
        }
        const ResultRow& row = g_all_rows[source_index];
        if (!BasketContains(row)) {
            ResultRow stored = row;
            stored.fields.resize(ResultHeaders().size());
            g_basket_rows.push_back(std::move(stored));
            ++added;
        }
    };

    for (int i = 0; i < count; ++i) {
        if (ListView_GetCheckState(g_results, i)) {
            ++checked;
            add_index(i);
        }
    }
    if (checked == 0) {
        int selected = ListView_GetNextItem(g_results, -1, LVNI_SELECTED);
        if (selected >= 0) {
            add_index(selected);
        }
    }

    SaveBasket();
    std::wostringstream message;
    message << L"Корзина: добавлено " << added << L", всего " << g_basket_rows.size() << L".\r\n";
    AppendLog(message.str());
}

constexpr int kSymbolListId = 4001;
constexpr int kSymbolAllId = 4002;
constexpr int kSymbolNoneId = 4003;
constexpr int kSymbolApplyId = 4004;
constexpr int kSymbolCancelId = 4005;

std::wstring JoinSymbols(const std::vector<std::wstring>& symbols) {
    std::wostringstream out;
    for (size_t i = 0; i < symbols.size(); ++i) {
        if (i) {
            out << L", ";
        }
        out << symbols[i];
    }
    return out.str();
}

void SetAllListChecks(HWND list, bool checked) {
    int count = ListView_GetItemCount(list);
    for (int i = 0; i < count; ++i) {
        ListView_SetCheckState(list, i, checked);
    }
}

LRESULT CALLBACK SymbolPickerProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            HWND list = CreateWindowExW(WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"", WS_CHILD | WS_VISIBLE | LVS_REPORT | LVS_SINGLESEL, 16, 16, 250, 280, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kSymbolListId)), g_instance, nullptr);
            SendMessageW(list, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            ListView_SetExtendedListViewStyle(list, LVS_EX_FULLROWSELECT | LVS_EX_CHECKBOXES | LVS_EX_GRIDLINES);
            LVCOLUMNW col{};
            col.mask = LVCF_TEXT | LVCF_WIDTH;
            col.pszText = const_cast<LPWSTR>(L"Инструмент");
            col.cx = 220;
            ListView_InsertColumn(list, 0, &col);

            std::vector<std::wstring> selected = ParseSymbols(GetWindowTextString(g_symbols));
            std::set<std::wstring> selected_set(selected.begin(), selected.end());
            std::vector<std::wstring> all = ParseSymbols(kAvailableSymbols);
            for (const auto& symbol : selected) {
                if (std::find(all.begin(), all.end(), symbol) == all.end()) {
                    all.push_back(symbol);
                }
            }
            std::sort(all.begin(), all.end());

            for (size_t i = 0; i < all.size(); ++i) {
                LVITEMW item{};
                item.mask = LVIF_TEXT;
                item.iItem = static_cast<int>(i);
                item.pszText = all[i].data();
                int inserted = ListView_InsertItem(list, &item);
                ListView_SetCheckState(list, inserted, selected_set.count(all[i]) > 0);
            }

            HWND all_btn = CreateWindowExW(0, L"BUTTON", L"Выбрать все", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 282, 18, 120, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kSymbolAllId)), g_instance, nullptr);
            HWND none_btn = CreateWindowExW(0, L"BUTTON", L"Снять все", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 282, 56, 120, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kSymbolNoneId)), g_instance, nullptr);
            HWND apply_btn = CreateWindowExW(0, L"BUTTON", L"Применить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 282, 244, 120, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kSymbolApplyId)), g_instance, nullptr);
            HWND cancel_btn = CreateWindowExW(0, L"BUTTON", L"Отмена", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 282, 282, 120, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kSymbolCancelId)), g_instance, nullptr);
            for (HWND control : {all_btn, none_btn, apply_btn, cancel_btn}) {
                SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            }
            return 0;
        }
        case WM_COMMAND: {
            HWND list = GetDlgItem(hwnd, kSymbolListId);
            int id = LOWORD(wparam);
            if (id == kSymbolAllId) {
                SetAllListChecks(list, true);
                return 0;
            }
            if (id == kSymbolNoneId) {
                SetAllListChecks(list, false);
                return 0;
            }
            if (id == kSymbolApplyId) {
                std::vector<std::wstring> selected;
                int count = ListView_GetItemCount(list);
                for (int i = 0; i < count; ++i) {
                    if (!ListView_GetCheckState(list, i)) {
                        continue;
                    }
                    wchar_t buffer[128]{};
                    ListView_GetItemText(list, i, 0, buffer, static_cast<int>(std::size(buffer)));
                    std::wstring symbol = Trim(buffer);
                    if (!symbol.empty()) {
                        selected.push_back(symbol);
                    }
                }
                SetControlText(g_symbols, selected.empty() ? kDefaultSymbols : JoinSymbols(selected));
                DestroyWindow(hwnd);
                return 0;
            }
            if (id == kSymbolCancelId) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void OpenSymbolPicker() {
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = SymbolPickerProc;
        wc.hInstance = g_instance;
        wc.hIcon = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = g_brush_window;
        wc.lpszClassName = L"TimePatternSymbolPicker";
        wc.hIconSm = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        RegisterClassExW(&wc);
        registered = true;
    }

    HWND picker = CreateWindowExW(
        WS_EX_APPWINDOW,
        L"TimePatternSymbolPicker",
        L"Выбор инструментов",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        430,
        370,
        g_main,
        nullptr,
        g_instance,
        nullptr);
    ShowWindow(picker, SW_SHOW);
    UpdateWindow(picker);
}

LRESULT CALLBACK ModePickerProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    constexpr int listId = 1, allId = 2, noneId = 3, applyId = 4, cancelId = 5;
    switch (msg) {
        case WM_CREATE: {
            HWND list = CreateWindowExW(WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"",
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | LVS_REPORT | LVS_SINGLESEL,
                16, 16, 590, 370, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(listId)), g_instance, nullptr);
            SendMessageW(list, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            ListView_SetExtendedListViewStyle(list, LVS_EX_FULLROWSELECT | LVS_EX_CHECKBOXES | LVS_EX_DOUBLEBUFFER);
            LVCOLUMNW col{}; col.mask = LVCF_TEXT | LVCF_WIDTH;
            col.pszText = const_cast<LPWSTR>(L"Отметьте один или несколько режимов"); col.cx = 565;
            ListView_InsertColumn(list, 0, &col);
            for (int i = 0; i < static_cast<int>(std::size(kResearchModes)); ++i) {
                LVITEMW item{}; item.mask = LVIF_TEXT; item.iItem = i;
                item.pszText = const_cast<LPWSTR>(kResearchModes[i].label);
                ListView_InsertItem(list, &item);
                ListView_SetCheckState(list, i, std::find(g_selected_modes.begin(), g_selected_modes.end(), i) != g_selected_modes.end());
            }
            HWND note = CreateWindowExW(0, L"STATIC",
                L"Результаты объединяются. Для разворотов загрузится H1, для H1/M15 — M15.\nОстальные режимы используют выбранные ТФ. Горизонт задаётся в барах каждого ТФ.",
                WS_CHILD | WS_VISIBLE, 16, 397, 590, 44, hwnd, nullptr, g_instance, nullptr);
            SendMessageW(note, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            const wchar_t* labels[] = {L"Выбрать все", L"Снять все", L"Применить", L"Отмена"};
            for (int i = 0; i < 4; ++i) {
                HWND btn = CreateWindowExW(0, L"BUTTON", labels[i], WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                    16+i*150, 452, 140, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(i+2)), g_instance, nullptr);
                SendMessageW(btn, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            }
            return 0;
        }
        case WM_COMMAND: {
            HWND list = GetDlgItem(hwnd, listId);
            if (LOWORD(wparam) == allId || LOWORD(wparam) == noneId) {
                SetAllListChecks(list, LOWORD(wparam) == allId); return 0;
            }
            if (LOWORD(wparam) == cancelId) { DestroyWindow(hwnd); return 0; }
            if (LOWORD(wparam) == applyId) {
                std::vector<int> selected;
                for (int i = 0; i < static_cast<int>(std::size(kResearchModes)); ++i)
                    if (ListView_GetCheckState(list, i)) selected.push_back(i);
                if (selected.empty()) {
                    MessageBoxW(hwnd, L"Отметьте хотя бы один режим.", L"Режимы исследования", MB_OK | MB_ICONINFORMATION);
                    return 0;
                }
                g_selected_modes = std::move(selected);
                std::wstring caption = g_selected_modes.size() == 1 ? kResearchModes[g_selected_modes.front()].label :
                    L"Выбрано режимов: " + std::to_wstring(g_selected_modes.size()) + L" — изменить...";
                SetWindowTextW(g_analysis_mode, caption.c_str());
                SetWindowTextW(g_ev_report, g_selected_modes.size() > 1 || g_selected_modes.front() == 14 ? L"Сводка исследования" : L"Отчёт исследования");
                DestroyWindow(hwnd); return 0;
            }
            break;
        }
        case WM_CLOSE: DestroyWindow(hwnd); return 0;
        case WM_DESTROY:
            g_mode_picker = nullptr; EnableWindow(g_main, TRUE); SetForegroundWindow(g_main); return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void OpenModePicker() {
    if (g_mode_picker) { SetForegroundWindow(g_mode_picker); return; }
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{}; wc.cbSize = sizeof(wc); wc.lpfnWndProc = ModePickerProc;
        wc.hInstance = g_instance; wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW+1); wc.lpszClassName = L"TimePatternModePicker";
        RegisterClassExW(&wc); registered = true;
    }
    g_mode_picker = CreateWindowExW(WS_EX_CONTROLPARENT, L"TimePatternModePicker", L"Выбор режимов исследования",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU, CW_USEDEFAULT, CW_USEDEFAULT, 640, 535,
        g_main, nullptr, g_instance, nullptr);
    if (g_mode_picker) { EnableWindow(g_main, FALSE); ShowWindow(g_mode_picker, SW_SHOW); }
}

constexpr int kFilterApplyId = 6101;
constexpr int kFilterClearId = 6102;
constexpr int kFilterCloseId = 6103;
constexpr int kFilterEditBaseId = 6200;

LRESULT CALLBACK FilterWindowProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            g_filter_window = hwnd;
            g_filter_edits.assign(kResultColumnCount, nullptr);
            const auto& titles = ResultColumnTitles();
            if (g_result_filters.size() < kResultColumnCount) {
                g_result_filters.resize(kResultColumnCount);
            }
            int label_w = 112;
            int edit_w = 150;
            int row_h = 30;
            for (size_t i = 0; i < kResultColumnCount; ++i) {
                int block = static_cast<int>(i) / 12;
                int row = static_cast<int>(i) % 12;
                int x = 16 + block * 300;
                int y = 18 + row * row_h;
                HWND label = CreateWindowExW(0, L"STATIC", titles[i].c_str(), WS_CHILD | WS_VISIBLE, x, y + 5, label_w, 22, hwnd, nullptr, g_instance, nullptr);
                HWND edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", i < g_result_filters.size() ? g_result_filters[i].c_str() : L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP, x + label_w, y, edit_w, 24, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kFilterEditBaseId + i)), g_instance, nullptr);
                SendMessageW(label, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
                SendMessageW(edit, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
                g_filter_edits[i] = edit;
            }

            HWND apply = CreateWindowExW(0, L"BUTTON", L"Применить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 16, 394, 130, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kFilterApplyId)), g_instance, nullptr);
            HWND clear = CreateWindowExW(0, L"BUTTON", L"Очистить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 156, 394, 120, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kFilterClearId)), g_instance, nullptr);
            HWND close = CreateWindowExW(0, L"BUTTON", L"Закрыть", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 476, 394, 120, 32, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kFilterCloseId)), g_instance, nullptr);
            for (HWND control : {apply, clear, close}) {
                SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            }
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wparam);
            if (id == kFilterApplyId) {
                g_result_filters.assign(kResultColumnCount, L"");
                for (size_t i = 0; i < kResultColumnCount && i < g_filter_edits.size(); ++i) {
                    g_result_filters[i] = Trim(GetWindowTextString(g_filter_edits[i]));
                }
                DisplayResults();
                AppendLog(L"\r\nФильтры таблицы применены.\r\n");
                return 0;
            }
            if (id == kFilterClearId) {
                g_result_filters.assign(kResultColumnCount, L"");
                for (HWND edit : g_filter_edits) {
                    if (edit) {
                        SetWindowTextW(edit, L"");
                    }
                }
                DisplayResults();
                AppendLog(L"\r\nФильтры таблицы очищены.\r\n");
                return 0;
            }
            if (id == kFilterCloseId) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            g_filter_window = nullptr;
            g_filter_edits.clear();
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void OpenFilterWindow() {
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = FilterWindowProc;
        wc.hInstance = g_instance;
        wc.hIcon = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = g_brush_window;
        wc.lpszClassName = L"TimePatternFilterWindow";
        wc.hIconSm = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        RegisterClassExW(&wc);
        registered = true;
    }
    if (g_filter_window) {
        SetForegroundWindow(g_filter_window);
        return;
    }
    HWND window = CreateWindowExW(WS_EX_APPWINDOW, L"TimePatternFilterWindow", L"Фильтры таблицы", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU, CW_USEDEFAULT, CW_USEDEFAULT, 630, 470, g_main, nullptr, g_instance, nullptr);
    ShowWindow(window, SW_SHOW);
    UpdateWindow(window);
}

bool EnsureLatestSettingsFile() {
    std::filesystem::create_directories(g_data_dir);
    g_last_settings_path = (std::filesystem::path(g_data_dir) / L"latest_settings.json").wstring();
    return WriteUtf8File(g_last_settings_path, BuildSettingsJson());
}

std::filesystem::path CreateSavedRun(const std::wstring& kind) {
    const auto root = std::filesystem::path(g_data_dir) / L"history";
    std::filesystem::create_directories(root);
    SYSTEMTIME now{}; GetLocalTime(&now);
    wchar_t stamp[80]{};
    swprintf_s(stamp, L"%04u-%02u-%02u_%02u-%02u-%02u_%03u", now.wYear, now.wMonth,
        now.wDay, now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
    for (int suffix = 0; suffix < 1000; ++suffix) {
        auto folder = root / (std::wstring(stamp) + L"_" + kind + L"_" + std::to_wstring(GetCurrentProcessId()) + L"_" + std::to_wstring(suffix));
        if (std::filesystem::create_directory(folder)) return folder;
    }
    throw std::runtime_error("Could not allocate history directory");
}

void RefreshHistory();

void FinishTool(std::unique_ptr<ToolPayload> payload) {
    g_running = false;
    EnableWindow(g_analyze, TRUE);
    const auto folder = std::filesystem::path(payload->run_dir);
    WriteUtf8File((folder/L"process.log").wstring(), payload->output);
    if ((payload->exit_code == 0 || payload->exit_code == 2) && std::filesystem::exists(folder/L"basket.json")) {
        // Update only candidates still present in the working basket; the archive stays immutable.
        const auto working_path = g_basket_path;
        g_basket_path = (folder/L"basket.json").wstring(); LoadBasket();
        const auto updated = g_basket_rows;
        g_basket_path = working_path; LoadBasket();
        for (auto& row : g_basket_rows) {
            for (const auto& result : updated) if (RowSignature(row) == RowSignature(result)) { row = result; break; }
        }
        SaveBasket(); FillBasketList();
    }
    AppendLog(L"\r\n[" + payload->title + L"]\r\n" + payload->output + L"\r\nСохранено в истории: " + folder.wstring() + L"\r\n");
    RefreshHistory();
    MessageBoxW(g_main, L"Расчёт сохранён в истории. Откройте «История» для просмотра отчёта и кандидатов.",
        payload->exit_code == 0 || payload->exit_code == 2 ? L"Бэктест завершён" : L"Бэктест завершился с ошибкой — журнал сохранён", MB_OK);
}

void StartBasketBacktest() {
    if (g_running || g_autotrade_mode) {
        MessageBoxW(g_main, L"Дождитесь окончания расчёта и остановите автоторговлю перед бэктестом.", L"Бэктест", MB_OK); return;
    }
    if (g_basket_rows.empty()) {
        MessageBoxW(g_main, L"Корзина пуста. Отметь кандидатов в таблице и нажми 'Добавить в корзину'.", L"Бэктест", MB_ICONINFORMATION);
        return;
    }
    for (const auto& row : g_basket_rows) {
        std::wstring research_mode = ToLower(FieldValue(row, L"analysis_mode"));
        if (research_mode == L"pattern_search" || research_mode == L"flag_patterns" || research_mode == L"sharp_sweeps" || research_mode == L"level_acceptance" || research_mode == L"context_patterns" || research_mode == L"ev_patterns" || research_mode == L"trend_reversal" || research_mode == L"mtf_reversal" || research_mode == L"trend_following") {
            MessageBoxW(
                g_main,
                L"Для исследовательских режимов паттернов, флагов и выносов SL/TP намеренно не подбираются.\n"
                L"Этот режим показывает направление и EV после расходов на фиксированном горизонте; торговый допуск он не выдаёт.",
                L"Паттерн без SL/TP",
                MB_ICONINFORMATION);
            return;
        }
    }
    if (!EnsureLatestSettingsFile() || !SaveBasket()) {
        MessageBoxW(g_main, L"Не удалось сохранить настройки или корзину.", L"Бэктест", MB_ICONWARNING);
        return;
    }
    std::wstring bridge_script = FindBridgeScript();
    if (bridge_script.empty()) {
        MessageBoxW(g_main, L"Python-мост не найден.", L"Бэктест", MB_ICONWARNING);
        return;
    }
    std::filesystem::path folder;
    try {
        folder = CreateSavedRun(L"backtest");
        if (!WriteUtf8File((folder/L"settings.json").wstring(), BuildSettingsJson()) ||
            !WriteUtf8File((folder/L"basket_input.json").wstring(), BasketJson())) throw std::runtime_error("snapshot");
    } catch (const std::exception&) {
        MessageBoxW(g_main, L"Не удалось сохранить исходные данные бэктеста.", L"История", MB_ICONERROR); return;
    }
    g_running = true; EnableWindow(g_analyze, FALSE);
    std::wostringstream command;
    command << L"py -3.14 -X utf8 \"" << bridge_script << L"\" saved-run --kind backtest --run-dir \""
            << folder.wstring() << L"\" --data-dir \"" << g_data_dir << L"\"";
    AppendLog(L"\r\nБэктест корзины запущен; отдельная запись истории создана.\r\n");
    std::thread([command=command.str(), folder]() {
        ProcessResult result = RunProcessCapture(command, g_exe_dir);
        auto* payload = new ToolPayload{result.exit_code, L"Бэктест корзины", result.output, folder.wstring()};
        PostMessageW(g_main, WM_TOOL_DONE, 0, reinterpret_cast<LPARAM>(payload));
    }).detach();
}

void OpenAutotradeWindow();
void StartAutotradeMode();

void StartAutotradeCheck() {
    OpenAutotradeWindow();
    StartAutotradeMode();
}

constexpr int kBasketListId = 5001;
constexpr int kBasketBacktestId = 5002;
constexpr int kBasketAutotradeId = 5003;
constexpr int kBasketRemoveId = 5004;
constexpr int kBasketCloseId = 5005;

std::wstring CandidateTypeText(const ResultRow& row) {
    std::wstring mode = ToLower(FieldValue(row, L"analysis_mode"));
    if (mode == L"trend_following") return L"Следование по тренду";
    if (mode == L"mtf_reversal") {
        return L"Развороты H1/M15 + старший TF";
    }
    if (mode == L"trend_reversal") {
        return L"Развороты после тренда H1";
    }
    if (mode == L"ev_patterns") {
        return L"Паттерны EV";
    }
    if (mode == L"context_patterns") {
        return L"Касания и сжатие без SL/TP";
    }
    if (mode == L"level_acceptance") {
        return L"Возврат/принятие уровня без SL/TP";
    }
    if (mode == L"sharp_sweeps") {
        return L"Резкие выносы без SL/TP";
    }
    if (mode == L"flag_patterns") {
        return L"Флаги без SL/TP";
    }
    if (mode == L"pattern_search") {
        return L"Паттерн без SL/TP";
    }
    if (mode == L"level_structure") {
        return L"Уровни v2";
    }
    if (mode == L"level_rebound") {
        return L"Устаревший уровень";
    }
    if (mode == L"local_nbar" || mode == L"streak_reversal") {
        return L"Барный";
    }
    if (mode == L"cross_asset_lead_lag") {
        return L"Межрыночный";
    }
    return L"Временной";
}

void FillBasketList() {
    if (!g_basket_list) {
        return;
    }
    ListView_DeleteAllItems(g_basket_list);
    std::vector<size_t> order;
    order.reserve(g_basket_rows.size());
    for (size_t i = 0; i < g_basket_rows.size(); ++i) {
        order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(), [](size_t a, size_t b) {
        return CandidateTypeText(g_basket_rows[a]) < CandidateTypeText(g_basket_rows[b]);
    });
    for (size_t display = 0; display < order.size(); ++display) {
        size_t i = order[display];
        const ResultRow& row = g_basket_rows[i];
        std::wstring type = CandidateTypeText(row);
        std::wstring symbol = FieldValue(row, L"symbol");
        if (symbol.empty() && !row.fields.empty()) symbol = row.fields[0];
        std::wstring tf = FieldValue(row, L"timeframe");
        std::wstring window = FieldValue(row, L"window");
        std::wstring direction = FieldValue(row, L"direction");
        if (direction == L"LONG") direction = L"Рост";
        if (direction == L"SHORT") direction = L"Падение";
        std::wstring ev = FieldValue(row, L"ev_oos_usd");

        LVITEMW item{};
        item.mask = LVIF_TEXT | LVIF_PARAM;
        item.iItem = static_cast<int>(display);
        item.pszText = type.data();
        item.lParam = static_cast<LPARAM>(i);
        int inserted = ListView_InsertItem(g_basket_list, &item);
        std::vector<std::wstring> values = {symbol, tf, window, direction, ev};
        for (int col = 0; col < static_cast<int>(values.size()); ++col) {
            ListView_SetItemText(g_basket_list, inserted, col + 1, values[static_cast<size_t>(col)].data());
        }
    }
}

LRESULT CALLBACK BasketProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            g_basket_window = hwnd;
            g_basket_list = CreateWindowExW(WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"", WS_CHILD | WS_VISIBLE | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS, 16, 16, 760, 360, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kBasketListId)), g_instance, nullptr);
            SendMessageW(g_basket_list, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            ListView_SetExtendedListViewStyle(g_basket_list, LVS_EX_FULLROWSELECT | LVS_EX_GRIDLINES | LVS_EX_DOUBLEBUFFER);
            const wchar_t* titles[] = {L"Тип", L"Символ", L"ТФ", L"Кандидат", L"Напр.", L"EV OOS"};
            int widths[] = {92, 90, 54, 360, 82, 82};
            for (int i = 0; i < static_cast<int>(std::size(titles)); ++i) {
                LVCOLUMNW col{};
                col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_SUBITEM;
                col.pszText = const_cast<LPWSTR>(titles[i]);
                col.cx = widths[i];
                col.iSubItem = i;
                ListView_InsertColumn(g_basket_list, i, &col);
            }
            HWND backtest = CreateWindowExW(0, L"BUTTON", L"Бэктест SL/TP", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 16, 390, 150, 34, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kBasketBacktestId)), g_instance, nullptr);
            HWND autotrade = CreateWindowExW(0, L"BUTTON", L"Автотрейд DEMO", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 176, 390, 150, 34, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kBasketAutotradeId)), g_instance, nullptr);
            HWND remove = CreateWindowExW(0, L"BUTTON", L"Удалить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 316, 390, 120, 34, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kBasketRemoveId)), g_instance, nullptr);
            HWND close = CreateWindowExW(0, L"BUTTON", L"Закрыть", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 656, 390, 120, 34, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kBasketCloseId)), g_instance, nullptr);
            for (HWND control : {backtest, autotrade, remove, close}) {
                SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            }
            FillBasketList();
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wparam);
            if (id == kBasketBacktestId) {
                StartBasketBacktest();
                return 0;
            }
            if (id == kBasketAutotradeId) {
                StartAutotradeCheck();
                return 0;
            }
            if (id == kBasketRemoveId) {
                int selected = ListView_GetNextItem(g_basket_list, -1, LVNI_SELECTED);
                LVITEMW item{};
                item.mask = LVIF_PARAM;
                item.iItem = selected;
                if (selected >= 0 && ListView_GetItem(g_basket_list, &item) && static_cast<size_t>(item.lParam) < g_basket_rows.size()) {
                    g_basket_rows.erase(g_basket_rows.begin() + static_cast<size_t>(item.lParam));
                    SaveBasket();
                    FillBasketList();
                }
                return 0;
            }
            if (id == kBasketCloseId) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            g_basket_window = nullptr;
            g_basket_list = nullptr;
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void OpenBasketWindow() {
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = BasketProc;
        wc.hInstance = g_instance;
        wc.hIcon = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = g_brush_window;
        wc.lpszClassName = L"TimePatternBasketWindow";
        wc.hIconSm = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        RegisterClassExW(&wc);
        registered = true;
    }
    if (g_basket_window) {
        SetForegroundWindow(g_basket_window);
        return;
    }
    HWND window = CreateWindowExW(WS_EX_APPWINDOW, L"TimePatternBasketWindow", L"Корзина кандидатов", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 820, 500, g_main, nullptr, g_instance, nullptr);
    ShowWindow(window, SW_SHOW);
    UpdateWindow(window);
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

constexpr int kAutotradeTimerId = 7001;
constexpr int kAutotradeStartId = 7002;
constexpr int kAutotradeStopId = 7003;
constexpr int kAutotradeListId = 7004;

std::vector<CurvePoint> LoadAutotradePnl(const std::wstring& path, const std::wstring& type_filter = L"") {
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
        auto fields = ParseCsvLine(line);
        if (fields.size() < 7) {
            continue;
        }
        std::wstring type = fields[1];
        if (!type_filter.empty() && type != type_filter) {
            continue;
        }
        CurvePoint point;
        point.date = fields[0];
        point.period = type;
        point.pnl = ParseDoubleInvariant(fields[6]);
        point.cumulative = 0.0;
        points.push_back(point);
    }
    return points;
}

void FillAutotradeStatusList() {
    if (!g_autotrade_list) {
        return;
    }
    ListView_DeleteAllItems(g_autotrade_list);
    std::wstring text = ReadUtf8File(g_autotrade_status_path);
    std::wistringstream stream(text);
    std::wstring line;
    bool header = true;
    int row_index = 0;
    double total_net = 0.0;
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
        auto fields = ParseCsvLine(line);
        if (fields.size() < 9) {
            continue;
        }
        double net = ParseDoubleInvariant(fields[6]);
        total_net += net;
        LVITEMW item{};
        item.mask = LVIF_TEXT;
        item.iItem = row_index++;
        item.pszText = fields[1].data();
        int inserted = ListView_InsertItem(g_autotrade_list, &item);
        std::vector<std::wstring> values = {fields[2], fields[3], fields[4], fields[5], fields[6], fields[7]};
        for (int col = 0; col < static_cast<int>(values.size()); ++col) {
            ListView_SetItemText(g_autotrade_list, inserted, col + 1, values[static_cast<size_t>(col)].data());
        }
    }
    if (g_autotrade_status) {
        std::wostringstream status;
        status << std::fixed << std::setprecision(2)
               << (g_autotrade_mode ? L"Режим торговли: включен" : L"Режим торговли: остановлен")
               << L"    Кандидатов: " << row_index
               << L"    Чистый net: $" << total_net;
        SetWindowTextW(g_autotrade_status, status.str().c_str());
    }
}

void StartAutotradeCycle() {
    if (!g_autotrade_mode || g_autotrade_cycle_running.exchange(true)) {
        return;
    }
    if (!EnsureLatestSettingsFile()) {
        g_autotrade_cycle_running = false;
        MessageBoxW(g_main, L"Не удалось сохранить настройки.", L"Автотрейд", MB_ICONWARNING);
        return;
    }
    if (!std::filesystem::exists(g_basket_path) && !SaveBasket()) {
        g_autotrade_cycle_running = false;
        MessageBoxW(g_main, L"Не удалось сохранить корзину.", L"Автотрейд", MB_ICONWARNING);
        return;
    }
    std::wstring bridge_script = FindBridgeScript();
    if (bridge_script.empty()) {
        g_autotrade_cycle_running = false;
        MessageBoxW(g_main, L"Python-мост не найден.", L"Автотрейд", MB_ICONWARNING);
        return;
    }
    std::wostringstream command;
    command << L"py -3.14 -X utf8 "
            << L"\"" << bridge_script << L"\" autotrade "
            << L"--settings \"" << g_last_settings_path << L"\" "
            << L"--basket \"" << g_basket_path << L"\" "
            << L"--status \"" << g_autotrade_status_path << L"\" "
            << L"--pnl \"" << g_autotrade_pnl_path << L"\"";
    std::thread([command = command.str()]() {
        ProcessResult result = RunProcessCapture(command, g_exe_dir);
        auto* payload = new AutotradePayload{result.exit_code, result.output};
        PostMessageW(g_main, WM_AUTOTRADE_DONE, 0, reinterpret_cast<LPARAM>(payload));
    }).detach();
}

void StopAutotradeMode() {
    g_autotrade_mode = false;
    if (g_autotrade_window) {
        KillTimer(g_autotrade_window, kAutotradeTimerId);
    }
    FillAutotradeStatusList();
}

void StartAutotradeMode() {
    if (g_running) { MessageBoxW(g_main,L"Дождитесь окончания текущего расчёта.",L"Автотрейд",MB_OK); return; }
    if (g_basket_rows.empty()) {
        MessageBoxW(g_main, L"Корзина пуста. Сначала добавь кандидатов.", L"Автотрейд", MB_ICONINFORMATION);
        return;
    }
    OpenAutotradeWindow();
    if (g_autotrade_mode) {
        StartAutotradeCycle();
        return;
    }
    int answer = MessageBoxW(
        g_autotrade_window ? g_autotrade_window : g_main,
        L"Автотрейд будет открывать сделки только на DEMO-счете в терминале MT5 IC Markets Global. На реальном счете Python-мост откажется торговать. Продолжить?",
        L"Автотрейд IC Markets DEMO",
        MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2);
    if (answer != IDYES) {
        return;
    }
    g_autotrade_mode = true;
    g_autotrade_start_tick = GetTickCount64();
    if (g_autotrade_window) {
        SetTimer(g_autotrade_window, kAutotradeTimerId, 60000, nullptr);
    }
    AppendLog(L"\r\nАвтотрейд: режим торговли включен.\r\n");
    StartAutotradeCycle();
    FillAutotradeStatusList();
}

void FinishAutotradeCycle(std::unique_ptr<AutotradePayload> payload) {
    g_autotrade_cycle_running = false;
    std::wostringstream text;
    text << L"\r\n[Автотрейд] exit=" << payload->exit_code << L"\r\n" << payload->output << L"\r\n";
    AppendLog(text.str());
    FillAutotradeStatusList();
    if (g_autotrade_window) {
        InvalidateRect(g_autotrade_window, nullptr, TRUE);
    }
}

LRESULT CALLBACK AutotradeWindowProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            g_autotrade_window = hwnd;
            g_autotrade_status = CreateWindowExW(0, L"STATIC", L"Режим торговли: остановлен", WS_CHILD | WS_VISIBLE, 16, 14, 820, 24, hwnd, nullptr, g_instance, nullptr);
            SendMessageW(g_autotrade_status, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            HWND start = CreateWindowExW(0, L"BUTTON", L"Запустить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 850, 10, 110, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kAutotradeStartId)), g_instance, nullptr);
            HWND stop = CreateWindowExW(0, L"BUTTON", L"Остановить", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 970, 10, 110, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kAutotradeStopId)), g_instance, nullptr);
            SendMessageW(start, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            SendMessageW(stop, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);
            g_autotrade_list = CreateWindowExW(WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"", WS_CHILD | WS_VISIBLE | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS, 16, 52, 1064, 230, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kAutotradeListId)), g_instance, nullptr);
            SendMessageW(g_autotrade_list, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            ListView_SetExtendedListViewStyle(g_autotrade_list, LVS_EX_FULLROWSELECT | LVS_EX_GRIDLINES | LVS_EX_DOUBLEBUFFER);
            const wchar_t* titles[] = {L"Тип", L"Пара", L"ТФ", L"Кандидат", L"Напр.", L"Net $", L"Открыто"};
            int widths[] = {90, 82, 54, 520, 80, 90, 80};
            for (int i = 0; i < static_cast<int>(std::size(titles)); ++i) {
                LVCOLUMNW col{};
                col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_SUBITEM;
                col.pszText = const_cast<LPWSTR>(titles[i]);
                col.cx = widths[i];
                col.iSubItem = i;
                ListView_InsertColumn(g_autotrade_list, i, &col);
            }
            FillAutotradeStatusList();
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wparam);
            if (id == kAutotradeStartId) {
                StartAutotradeMode();
                return 0;
            }
            if (id == kAutotradeStopId) {
                StopAutotradeMode();
                return 0;
            }
            break;
        }
        case WM_TIMER:
            if (wparam == kAutotradeTimerId) {
                StartAutotradeCycle();
                return 0;
            }
            break;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            HBRUSH bg = CreateSolidBrush(RGB(12, 15, 28));
            FillRect(hdc, &rc, bg);
            DeleteObject(bg);

            RECT graph_area{16, 300, rc.right - 16, rc.bottom - 18};
            int gap = 14;
            int panel_h = std::max(90, static_cast<int>((graph_area.bottom - graph_area.top - gap * 2) / 3));
            std::vector<CurvePoint> all_points = LoadAutotradePnl(g_autotrade_pnl_path);
            std::vector<CurvePoint> time_points = LoadAutotradePnl(g_autotrade_pnl_path, L"time");
            std::vector<CurvePoint> bar_points = LoadAutotradePnl(g_autotrade_pnl_path, L"bar");
            RECT total_plot{graph_area.left, graph_area.top, graph_area.right, graph_area.top + panel_h};
            RECT time_plot{graph_area.left, total_plot.bottom + gap, graph_area.right, total_plot.bottom + gap + panel_h};
            RECT bar_plot{graph_area.left, time_plot.bottom + gap, graph_area.right, graph_area.bottom};
            DrawPnlPanel(hdc, all_points, L"Общий PnL по всем сделкам", total_plot, false);
            DrawPnlPanel(hdc, time_points, L"PnL временных кандидатов", time_plot, false);
            DrawPnlPanel(hdc, bar_points, L"PnL барных кандидатов", bar_plot, false);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE:
            StopAutotradeMode();
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            g_autotrade_window = nullptr;
            g_autotrade_list = nullptr;
            g_autotrade_status = nullptr;
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void OpenAutotradeWindow() {
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = AutotradeWindowProc;
        wc.hInstance = g_instance;
        wc.hIcon = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = g_brush_window;
        wc.lpszClassName = L"TimePatternAutotradeWindow";
        wc.hIconSm = LoadIconW(g_instance, MAKEINTRESOURCEW(IDI_APPICON));
        RegisterClassExW(&wc);
        registered = true;
    }
    if (g_autotrade_window) {
        SetForegroundWindow(g_autotrade_window);
        return;
    }
    HWND window = CreateWindowExW(WS_EX_APPWINDOW, L"TimePatternAutotradeWindow", L"Автотрейд IC Markets DEMO", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1120, 780, g_main, nullptr, g_instance, nullptr);
    ShowWindow(window, SW_SHOW);
    UpdateWindow(window);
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

void RefreshHistory() {
    if (!g_history_list) return;
    ListView_DeleteAllItems(g_history_list);
    g_history_paths.clear();
    std::error_code ec;
    const auto root = std::filesystem::path(g_data_dir)/L"history";
    if (!std::filesystem::exists(root, ec)) return;
    for (const auto& item : std::filesystem::directory_iterator(root, ec))
        if (item.is_directory(ec)) g_history_paths.push_back(item.path());
    std::sort(g_history_paths.rbegin(), g_history_paths.rend());
    for (size_t i=0; i<g_history_paths.size(); ++i) {
        auto fields = ParseCsvLine(Trim(ReadUtf8File((g_history_paths[i]/L"entry.csv").wstring())));
        fields.resize(7);
        if (fields[0].empty()) fields[0] = g_history_paths[i].filename().wstring();
        fields[1] = fields[1] == L"backtest" ? L"Бэктест SL/TP" : L"Исследование";
        const auto status = fields[2];
        fields[2] = status == L"complete" ? L"Завершён" : status == L"empty" ? L"Без результатов" :
            status == L"failed" ? L"Ошибка" : status == L"imported" ? L"Импорт" : L"Не завершён";
        LVITEMW item{}; item.mask = LVIF_TEXT; item.iItem = static_cast<int>(i); item.pszText = fields[0].data();
        int row = ListView_InsertItem(g_history_list, &item);
        for (int col=1; col<7; ++col) ListView_SetItemText(g_history_list, row, col, fields[col].data());
    }
}

void OpenSavedResults(const std::filesystem::path& folder) {
    if (g_running) { MessageBoxW(g_history_window, L"Дождитесь окончания текущего расчёта.", L"История", MB_OK); return; }
    if (!std::filesystem::exists(folder/L"results.csv")) {
        MessageBoxW(g_history_window, L"Таблица результатов не создана. Откройте папку и журнал расчёта.", L"История", MB_OK); return;
    }
    // Clear existing filters so a saved run cannot appear empty because of another run's filter.
    g_result_filters.assign(kResultColumnCount, L"");
    for (HWND edit : g_filter_edits) if (edit) SetWindowTextW(edit, L"");
    g_last_results_path = (folder/L"results.csv").wstring();
    g_last_summary_path = (folder/L"summary.txt").wstring();
    g_viewed_run = folder;
    LoadResultsCsv(g_last_results_path);
    LoadBasket();
    EnableWindow(g_open_csv, TRUE);
    SetWindowTextW(g_ev_report, L"Отчёт из истории");
    ReplaceLog(L"История: " + folder.filename().wstring() + L"\r\n" + ReadUtf8File(g_last_summary_path) +
        L"\r\nНастройки открытого расчёта находятся в истории. Поля нового запуска не изменены.\r\nВыберите строки и нажмите «Добавить в корзину» для дальнейшей работы.\r\n");
    SetForegroundWindow(g_main);
}

LRESULT CALLBACK HistoryProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_CREATE: {
            g_history_window = hwnd;
            g_history_list = CreateWindowExW(WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS,
                16,16,1000,360,hwnd,reinterpret_cast<HMENU>(static_cast<INT_PTR>(7401)),g_instance,nullptr);
            SendMessageW(g_history_list, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
            ListView_SetExtendedListViewStyle(g_history_list, LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER);
            const wchar_t* titles[] = {L"Дата / запуск", L"Тип", L"Статус", L"Инструменты", L"ТФ", L"Режимы", L"Строк"};
            int widths[] = {245,130,110,210,85,260,65};
            for (int i=0; i<7; ++i) {
                LVCOLUMNW col{}; col.mask=LVCF_TEXT|LVCF_WIDTH; col.pszText=const_cast<LPWSTR>(titles[i]); col.cx=widths[i];
                ListView_InsertColumn(g_history_list,i,&col);
            }
            const wchar_t* actions[] = {L"Открыть результаты",L"Отчёт",L"Настройки",L"Папка расчёта",L"Обновить"};
            for (int i=0; i<5; ++i) {
                HWND button=CreateWindowExW(0,L"BUTTON",actions[i],WS_CHILD|WS_VISIBLE|WS_TABSTOP,
                    16+i*195,390,185,34,hwnd,reinterpret_cast<HMENU>(static_cast<INT_PTR>(7410+i)),g_instance,nullptr);
                SendMessageW(button,WM_SETFONT,reinterpret_cast<WPARAM>(g_font),TRUE);
            }
            RefreshHistory(); return 0;
        }
        case WM_COMMAND: {
            int id=LOWORD(wparam);
            if (id==7414) { RefreshHistory(); return 0; }
            if (id<7410 || id>7413) break;
            int selected=ListView_GetNextItem(g_history_list,-1,LVNI_SELECTED);
            if (selected<0 || selected>=static_cast<int>(g_history_paths.size())) {
                MessageBoxW(hwnd,L"Выберите расчёт в списке.",L"История",MB_OK); return 0;
            }
            const auto folder=g_history_paths[selected];
            if (id==7410) OpenSavedResults(folder);
            else {
                auto target = id==7411 ? folder/L"report.html" : id==7412 ? folder/L"settings.json" : folder;
                if (std::filesystem::exists(target)) ShellExecuteW(hwnd,L"open",target.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
                else MessageBoxW(hwnd,L"Файл ещё не создан. Проверьте журнал в папке расчёта.",L"История",MB_OK);
            }
            return 0;
        }
        case WM_NOTIFY:
            if (reinterpret_cast<NMHDR*>(lparam)->hwndFrom==g_history_list && reinterpret_cast<NMHDR*>(lparam)->code==NM_DBLCLK)
                SendMessageW(hwnd,WM_COMMAND,7410,0);
            break;
        case WM_CLOSE: DestroyWindow(hwnd); return 0;
        case WM_DESTROY: g_history_window=nullptr; g_history_list=nullptr; return 0;
    }
    return DefWindowProcW(hwnd,msg,wparam,lparam);
}

void OpenHistory() {
    if (g_history_window) { RefreshHistory(); ShowWindow(g_history_window,SW_RESTORE); SetForegroundWindow(g_history_window); return; }
    auto script=FindBridgeScript();
    if (!script.empty()) {
        std::wstring command=L"py -3.14 -X utf8 \""+script+L"\" history-import --data-dir \""+g_data_dir+L"\"";
        auto imported=RunProcessCapture(command,g_exe_dir);
        if (imported.exit_code!=0) AppendLog(L"\r\nНе удалось импортировать последние старые результаты:\r\n"+imported.output);
    }
    static bool registered=false;
    if (!registered) {
        WNDCLASSEXW wc{}; wc.cbSize=sizeof(wc); wc.lpfnWndProc=HistoryProc; wc.hInstance=g_instance;
        wc.hCursor=LoadCursorW(nullptr,IDC_ARROW); wc.hbrBackground=g_brush_window; wc.lpszClassName=L"TimePatternHistory";
        RegisterClassExW(&wc); registered=true;
    }
    auto window=CreateWindowExW(WS_EX_APPWINDOW,L"TimePatternHistory",L"История расчётов — двойной клик открывает результаты",
        WS_OVERLAPPED|WS_CAPTION|WS_SYSMENU,CW_USEDEFAULT,CW_USEDEFAULT,1048,485,g_main,nullptr,g_instance,nullptr);
    ShowWindow(window,SW_SHOW);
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

    std::filesystem::path folder;
    try { folder = CreateSavedRun(L"analysis"); }
    catch (const std::exception&) { g_running = false; ReplaceLog(L"Не удалось создать папку истории."); return; }
    std::wstring settings_path = (folder/L"settings.json").wstring();
    g_last_results_path = (folder/L"results.csv").wstring();
    g_last_summary_path = (folder/L"summary.txt").wstring();
    g_viewed_run = folder;
    if (!WriteUtf8File(settings_path, BuildSettingsJson())) {
        g_running = false; ReplaceLog(L"Не удалось сохранить настройки расчёта."); return;
    }

    ClearResults();
    g_all_rows.clear();
    EnableWindow(g_analyze, FALSE);
    EnableWindow(g_open_csv, FALSE);
    g_analysis_start_tick = GetTickCount64();
    UpdateProgressUi(0, L"Запуск Python-моста");
    ReplaceLog(L"Запущен анализ. Обычные таймфреймы загружаются из MT5 в кэш программы; TICK читается из локальных parquet-тиков read-only.\r\n");

    std::thread([bridge_script, folder]() {
        std::wostringstream command;
        command << L"py -3.14 -X utf8 \"" << bridge_script << L"\" saved-run --kind analysis --run-dir \""
                << folder.wstring() << L"\" --data-dir \"" << g_data_dir << L"\"";

        ProcessResult result = RunProcessCapture(command.str(), g_exe_dir);
        auto* payload = new AnalysisPayload{result.exit_code, result.output};
        PostMessageW(g_main, WM_ANALYSIS_DONE, 0, reinterpret_cast<LPARAM>(payload));
    }).detach();
}

void FinishAnalysis(std::unique_ptr<AnalysisPayload> payload) {
    WriteUtf8File((g_viewed_run/L"process.log").wstring(), payload->output);
    RefreshHistory();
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
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_OWNERDRAW,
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
        L"DI", L"Тело", L"Хвост", L"Лидер", L"Импульс, бар", L"Порог ATR", L"Задержка, бар", L"Hit Train %", L"Hit Test %", L"EV Train $", L"EV Test $",
        L"Hit Val %", L"EV Val $", L"Всего %", L"N Train", L"N Test", L"N Val",
        L"Движ. Train %", L"Движ. Test %", L"PnL Train $", L"PnL Test $", L"Total Test $", L"Score 0–100",
        L"PF Test", L"Просадка Test $", L"CI Test от %", L"CI Test до %", L"Стабильность %", L"Walk-forward + %"};
    int widths[] = {76, 88, 44, 250, 102, 112, 104, 132, 112, 142, 82, 104, 86, 104, 72, 70, 88, 84, 92, 104, 68, 100, 94, 118, 102, 102, 88, 84, 96, 74, 76, 108, 92, 92, 104, 116};

    for (int i = 0; i < static_cast<int>(std::size(titles)); ++i) {
        LVCOLUMNW col{};
        col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_SUBITEM;
        col.pszText = const_cast<LPWSTR>(titles[i]);
        col.cx = widths[i];
        col.iSubItem = i;
        col.mask |= LVCF_FMT;
        col.fmt = i >= 14 ? LVCFMT_RIGHT : LVCFMT_LEFT;
        ListView_InsertColumn(g_results, i, &col);
    }
    // Change visual order only: CSV/subitem indexes and filters stay stable.
    int order[] = {0, 2, 3, 4, 29, 19, 16, 17, 23, 21, 22, 30, 31, 18, 14, 15,
                   1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 24, 25, 26, 27, 28, 32, 33, 34, 35};
    ListView_SetColumnOrderArray(g_results, static_cast<int>(kResultColumnCount), order);
    ListView_SetColumnWidth(g_results, 3, 285);
    ListView_SetColumnWidth(g_results, 4, 86);
    ListView_SetColumnWidth(g_results, 19, 110);
    ListView_SetColumnWidth(g_results, 29, 106);
}

void CreateControls(HWND hwnd) {
    g_source = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 100, 180, hwnd, reinterpret_cast<HMENU>(IDC_SOURCE), g_instance, nullptr);
    SendMessageW(g_source, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    SendMessageW(g_source, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Авто: MT5, TICK из архива"));
    SendMessageW(g_source, CB_SETCURSEL, 0, 0);

    g_analysis_mode = CreateButton(hwnd, IDC_ANALYSIS_MODE, L"Паттерны по EV — выбрать режимы...");
    g_score_help = CreateButton(hwnd, kScoreHelpId, L"Как читать Score");

    g_timeframe = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST, 0, 0, 100, 260, hwnd, reinterpret_cast<HMENU>(IDC_TIMEFRAME), g_instance, nullptr);
    SendMessageW(g_timeframe, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    for (const wchar_t* tf : {L"TICK", L"M1", L"M2", L"M5", L"M15", L"M30", L"H1", L"H4", L"D1"}) {
        SendMessageW(g_timeframe, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(tf));
    }
    SendMessageW(g_timeframe, CB_SETCURSEL, 6, 0);
    g_global_timeframes = CreateWindowExW(0, L"BUTTON", L"Все ТФ", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX, 0, 0, 120, 24, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_GLOBAL_TIMEFRAMES)), g_instance, nullptr);
    SendMessageW(g_global_timeframes, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_bold), TRUE);

    g_margin = CreateEdit(hwnd, IDC_MARGIN, L"50");
    g_leverage = CreateEdit(hwnd, IDC_LEVERAGE, L"100");
    g_split_in = CreateEdit(hwnd, IDC_SPLIT_IN, L"60");
    g_split_out = CreateEdit(hwnd, IDC_SPLIT_OUT, L"40");
    g_risk_per_trade = CreateEdit(hwnd, IDC_RISK_PER_TRADE, L"0.5");
    g_max_daily_loss = CreateEdit(hwnd, IDC_MAX_DAILY_LOSS, L"2");
    g_max_open_positions = CreateEdit(hwnd, IDC_MAX_OPEN_POSITIONS, L"5");
    g_local_min = CreateEdit(hwnd, IDC_LOCAL_MIN, L"2");
    g_local_max = CreateEdit(hwnd, IDC_LOCAL_MAX, L"5");
    g_local_horizon = CreateEdit(hwnd, IDC_LOCAL_HORIZON, L"1");
    g_local_horizon_max = CreateEdit(hwnd, IDC_LOCAL_HORIZON_MAX, L"3");
    g_tick_path = CreateEdit(hwnd, IDC_TICK_PATH, kDefaultTickPath);
    g_symbols = CreateEdit(hwnd, IDC_SYMBOLS, kDefaultSymbols, ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL);

    g_analyze = CreateButton(hwnd, IDC_ANALYZE, L"Найти кандидатов");
    g_ev_report = CreateButton(hwnd, IDC_EV_REPORT, L"Отчёт исследования");
    g_open_csv = CreateButton(hwnd, IDC_OPEN_CSV, L"Открыть CSV");
    g_shortcut = CreateButton(hwnd, IDC_SHORTCUT, L"Создать ярлык");
    g_history = CreateButton(hwnd, IDC_HISTORY, L"История");
    g_symbol_picker = CreateButton(hwnd, IDC_SYMBOL_PICKER, L"Пары...");
    g_add_basket = CreateButton(hwnd, IDC_ADD_BASKET, L"Добавить в корзину");
    g_open_basket = CreateButton(hwnd, IDC_OPEN_BASKET, L"Корзина");
    g_autotrade = CreateButton(hwnd, IDC_AUTOTRADE, L"Автотрейд DEMO");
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
    ListView_SetExtendedListViewStyle(g_results, LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER | LVS_EX_CHECKBOXES | LVS_EX_HEADERDRAGDROP);
    ListView_SetBkColor(g_results, RGB(255, 255, 255));
    ListView_SetTextBkColor(g_results, RGB(255, 255, 255));
    ListView_SetTextColor(g_results, RGB(30, 47, 70));
    InitResultsColumns();
    SetWindowSubclass(g_results, ResultsSubclassProc, 1, 0);
    g_result_filters.assign(kResultColumnCount, L"");
    g_filter_edits.assign(kResultColumnCount, nullptr);
    for (size_t i = 0; i < kResultColumnCount; ++i) {
        HWND edit = CreateWindowExW(
            WS_EX_CLIENTEDGE,
            L"EDIT",
            L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
            0, 0, 40, kInlineFilterHeight,
            hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(kInlineFilterEditBaseId + i)),
            g_instance,
            nullptr);
        SendMessageW(edit, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
        SendMessageW(edit, EM_SETCUEBANNER, TRUE, reinterpret_cast<LPARAM>(i >= 14 ? L"50<x<100" : L"фильтр"));
        g_filter_edits[i] = edit;
    }

    g_log = CreateWindowExW(
        WS_EX_CLIENTEDGE,
        L"EDIT",
        L"Фильтры: 50 — точно; 50<x<100 — между; 50<=x<=100 — включая границы; >50; 50..100.\r\nВыберите режим, инструменты и горизонт. EV — средний результат сделки после модельных расходов.\r\nДвойной клик по кандидату открывает график. Результаты исследования EV доступны отдельной кнопкой.\r\n",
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
    RECT rc{}; GetClientRect(hwnd, &rc);
    const int pad = 20, x = pad, left_w = 356;
    const int right_x = 400, right_w = std::max(460L, rc.right - right_x - pad);
    auto move = [](HWND h, int x, int y, int w, int ht) { MoveWindow(h, x, y, w, ht, TRUE); };
    static HWND labels[18]{};
    if (!labels[0]) {
        const wchar_t* titles[] = {L"Источник данных", L"Режим исследования", L"Маржа, $", L"Плечо",
            L"Train, %", L"Validation + Test, %", L"Горизонт — свечей после сигнала", L"Локальный архив тиков",
            L"Инструменты", L"Журнал расчёта", L"Таймфрейм", L"N от", L"N до", L"Горизонт от", L"до",
            L"DEMO риск, %", L"Дневной стоп, %", L"Позиций"};
        for (int i = 0; i < 18; ++i) labels[i] = CreateLabel(hwnd, titles[i], 0, 0, 100, 20);
    }
    int y = 116;
    move(labels[0],x,y,200,20); move(g_source,x,y+22,left_w,180); y+=50;
    move(labels[1],x,y,240,20); move(g_analysis_mode,x,y+22,left_w,28); y+=50;
    move(labels[10],x,y,100,20); move(g_timeframe,x,y+22,76,280);
    move(g_global_timeframes,x+86,y+23,112,24);
    move(labels[2],x+206,y,84,20); move(g_margin,x+206,y+22,68,27);
    move(labels[3],x+286,y,70,20); move(g_leverage,x+286,y+22,70,27); y+=51;
    move(labels[4],x,y,120,20); move(g_split_in,x,y+22,98,27);
    move(labels[5],x+120,y,226,20); move(g_split_out,x+120,y+22,100,27); y+=51;
    move(labels[11],x,y,68,20); move(g_local_min,x,y+22,64,27);
    move(labels[12],x+78,y,68,20); move(g_local_max,x+78,y+22,64,27);
    move(labels[13],x+168,y,120,20); move(g_local_horizon,x+168,y+22,74,27);
    move(labels[14],x+268,y,80,20); move(g_local_horizon_max,x+268,y+22,88,27); y+=51;
    move(labels[6],x,y,left_w,20); y+=27;
    move(labels[8],x,y,220,20); move(g_symbols,x,y+22,left_w-84,52);
    move(g_symbol_picker,x+left_w-76,y+22,76,52); y+=86;
    move(g_analyze,x,y,240,38); move(g_history,x+250,y,106,38); y+=47;
    move(g_ev_report,x,y,210,34); move(g_score_help,x+220,y,136,34); y+=43;
    move(g_open_csv,x,y,172,32); move(g_shortcut,x+184,y,172,32); y+=46;
    move(labels[15],x,y,110,20); move(g_risk_per_trade,x,y+22,90,26);
    move(labels[16],x+120,y,135,20); move(g_max_daily_loss,x+120,y+22,90,26);
    move(labels[17],x+264,y,92,20); move(g_max_open_positions,x+264,y+22,92,26); y+=51;
    move(labels[7],x,y,left_w,20); move(g_tick_path,x,y+22,left_w,26);

    const int list_top = 214;
    const int log_h = std::max(80, std::min(135, static_cast<int>(rc.bottom)/7));
    const int list_bottom = rc.bottom - log_h - 133;
    move(g_results,right_x,list_top+kInlineFilterHeight,right_w,std::max(160,list_bottom-list_top-kInlineFilterHeight));
    LayoutInlineFilters();
    int actions = list_bottom+10;
    int button_w = (right_w-20)/3;
    move(g_add_basket,right_x,actions,button_w,32);
    move(g_open_basket,right_x+button_w+10,actions,button_w,32);
    move(g_autotrade,right_x+2*(button_w+10),actions,button_w,32);
    move(g_progress_text,right_x,actions+44,right_w,20);
    move(g_progress,right_x,actions+68,right_w,6);
    move(labels[9],right_x,actions+85,right_w,20);
    move(g_log,right_x,actions+109,right_w,log_h);
}

void DrawUiText(HDC hdc, const std::wstring& text, RECT rc, HFONT font, COLORREF color) {
    auto old = SelectObject(hdc, font);
    SetBkMode(hdc, TRANSPARENT); SetTextColor(hdc, color);
    DrawTextW(hdc, text.c_str(), -1, &rc, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);
    SelectObject(hdc, old);
}

void PaintBackground(HWND hwnd) {
    PAINTSTRUCT ps{}; HDC hdc = BeginPaint(hwnd,&ps);
    RECT rc{}; GetClientRect(hwnd,&rc);
    FillRect(hdc,&rc,g_brush_window);
    RECT top{0,0,rc.right,94};
    HBRUSH navy=CreateSolidBrush(RGB(20,38,63)); FillRect(hdc,&top,navy); DeleteObject(navy);
    RECT accent{0,94,rc.right,97};
    HBRUSH blue=CreateSolidBrush(RGB(38,116,225)); FillRect(hdc,&accent,blue); DeleteObject(blue);
    DrawUiText(hdc,L"TIME PATTERN LAB",{24,13,rc.right-24,49},g_font_title,RGB(255,255,255));
    DrawUiText(hdc,L"Исследуйте преимущество  /  EV после расходов  /  Train → Validation → Test",
        {26,52,rc.right-24,82},g_font,RGB(187,209,237));

    int visible=0,positive=0;
    for (const auto& row:g_all_rows) {
        if (!RowPassesFilters(row)) continue;
        ++visible;
        double value=0.;
        if (row.fields.size()>19 && TryParseNumber(row.fields[19],&value) && value>0) ++positive;
    }
    int card_w=std::max(145L,(rc.right-420-20)/3);
    const std::wstring values[]={std::to_wstring(visible),std::to_wstring(positive),L"Score 0–100"};
    const wchar_t* captions[]={L"Кандидатов в таблице",L"Положительный EV Val",L"Начальная сортировка"};
    for (int i=0;i<3;++i) {
        int x=400+i*(card_w+10);
        HBRUSH card=CreateSolidBrush(RGB(255,255,255));
        HPEN border=CreatePen(PS_SOLID,1,RGB(221,229,240));
        auto ob=SelectObject(hdc,card); auto op=SelectObject(hdc,border);
        RoundRect(hdc,x,110,x+card_w,180,12,12);
        SelectObject(hdc,ob);SelectObject(hdc,op);DeleteObject(card);DeleteObject(border);
        DrawUiText(hdc,captions[i],{x+14,116,x+card_w-10,139},g_font,RGB(91,108,133));
        DrawUiText(hdc,values[i],{x+14,142,x+card_w-10,173},g_font_bold,RGB(28,63,107));
    }
    DrawUiText(hdc,L"EV — средний net на сделку  ·  В паттернах Hit — направление до затрат  ·  Двойной клик: график",
        {400,185,rc.right-20,209},g_font,RGB(79,97,123));
    if (g_all_rows.empty()) {
        // ListView empty markup is set separately so this remains visible over its white background.
        DrawUiText(hdc,L"",{400,250,rc.right-20,280},g_font,RGB(79,97,123));
    }
    EndPaint(hwnd,&ps);
}

bool DrawMainButton(const DRAWITEMSTRUCT* item) {
    if (!item || item->CtlType!=ODT_BUTTON) return false;
    bool primary=item->CtlID==IDC_ANALYZE;
    bool disabled=(item->itemState&ODS_DISABLED)!=0;
    bool pressed=(item->itemState&ODS_SELECTED)!=0;
    COLORREF fill=disabled?RGB(233,238,245):primary?(pressed?RGB(23,77,150):RGB(37,105,201)):(pressed?RGB(226,234,246):RGB(255,255,255));
    COLORREF edge=primary?fill:RGB(205,216,231);
    HBRUSH brush=CreateSolidBrush(fill); HPEN pen=CreatePen(PS_SOLID,1,edge);
    auto ob=SelectObject(item->hDC,brush);auto op=SelectObject(item->hDC,pen);
    const RECT& r=item->rcItem;
    RoundRect(item->hDC,r.left,r.top,r.right,r.bottom,9,9);
    SelectObject(item->hDC,ob);SelectObject(item->hDC,op);DeleteObject(brush);DeleteObject(pen);
    wchar_t title[160]{};GetWindowTextW(item->hwndItem,title,160);
    SetBkMode(item->hDC,TRANSPARENT);
    SetTextColor(item->hDC,disabled?RGB(146,159,178):primary?RGB(255,255,255):RGB(37,65,103));
    auto font=SelectObject(item->hDC,g_font_bold);RECT text=r;
    DrawTextW(item->hDC,title,-1,&text,DT_CENTER|DT_VCENTER|DT_SINGLELINE|DT_END_ELLIPSIS);
    SelectObject(item->hDC,font);
    if (item->itemState&ODS_FOCUS) {RECT focus=r;InflateRect(&focus,-4,-4);DrawFocusRect(item->hDC,&focus);}
    return true;
}

LRESULT HandleColorMessage(WPARAM wparam, LPARAM lparam, bool is_edit) {
    HDC hdc = reinterpret_cast<HDC>(wparam);
    HWND control = reinterpret_cast<HWND>(lparam);
    SetBkMode(hdc, TRANSPARENT);
    if (is_edit || control == g_log) {
        SetTextColor(hdc, RGB(33, 51, 76));
        SetBkColor(hdc, RGB(255, 255, 255));
        return reinterpret_cast<LRESULT>(g_brush_edit);
    }
    SetTextColor(hdc, RGB(71, 88, 113));
    SetBkColor(hdc, RGB(243, 246, 250));
    return reinterpret_cast<LRESULT>(g_brush_window);
}

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_GETMINMAXINFO: {
            auto* limits=reinterpret_cast<MINMAXINFO*>(lparam);
            limits->ptMinTrackSize={1160,860};
            return 0;
        }
        case WM_DRAWITEM:
            if (DrawMainButton(reinterpret_cast<DRAWITEMSTRUCT*>(lparam))) return TRUE;
            break;

        case WM_CREATE:
            CreateControls(hwnd);
            LoadBasket();
            return 0;

        case WM_SIZE:
            LayoutControls(hwnd);
            InvalidateRect(hwnd, nullptr, TRUE);
            return 0;

        case WM_LAYOUT_FILTERS:
            LayoutInlineFilters();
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

        case WM_COMMAND: {
            int command_id = LOWORD(wparam);
            if (command_id == IDC_ANALYSIS_MODE && HIWORD(wparam) == BN_CLICKED) {
                OpenModePicker();
                return 0;
            }
            if (command_id == kScoreHelpId && HIWORD(wparam) == BN_CLICKED) {
                MessageBoxW(hwnd,
                    L"Score v2: от 0 до 100, выше — устойчивее результат на Train/Validation.\n\n"
                    L"Учитывает net EV, размер выборки, разброс по последовательным блокам, просадку, "
                    L"ухудшение относительно Train, удвоенные расходы и удаление лучших 5% сделок.\n\n"
                    L"Final Test не влияет на балл. Score — сравнительная оценка, а не вероятность прибыли. "
                    L"Сохраняются все рассчитанные кандидаты с EV > 0 на Train, Validation и Test, без лимита строк. "
                    L"Test участвует в фильтре сохранения: после отбора нужна новая независимая проверка. "
                    L"Многократный поиск на той же истории не даёт независимого подтверждения.\n\n"
                    L"В CSV сохранены score_status и компоненты оценки. Старые результаты нужно пересчитать.",
                    L"Score — надёжность на разработке", MB_OK | MB_ICONINFORMATION);
                return 0;
            }
            if (command_id >= kInlineFilterEditBaseId &&
                command_id < kInlineFilterEditBaseId + static_cast<int>(kResultColumnCount) &&
                HIWORD(wparam) == EN_CHANGE) {
                size_t index = static_cast<size_t>(command_id - kInlineFilterEditBaseId);
                if (index < g_result_filters.size() && index < g_filter_edits.size()) {
                    g_result_filters[index] = Trim(GetWindowTextString(g_filter_edits[index]));
                    DisplayResults();
                    LayoutInlineFilters();
                }
                return 0;
            }
            switch (LOWORD(wparam)) {
                case IDC_EV_REPORT: {
                    if (!g_viewed_run.empty() && std::filesystem::exists(g_viewed_run/L"report.html")) {
                        ShellExecuteW(hwnd, L"open", (g_viewed_run/L"report.html").c_str(), nullptr, nullptr, SW_SHOWNORMAL); return 0;
                    }
                    if (g_selected_modes.size() > 1 || g_selected_modes.front() == 14) {
                        if (std::filesystem::exists(g_last_summary_path))
                            ShellExecuteW(hwnd, L"open", g_last_summary_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                        else MessageBoxW(hwnd, L"Сначала выполните исследование.", L"Сводка", MB_OK);
                        return 0;
                    }
                    const bool mtf = g_selected_modes.size() == 1 && g_selected_modes.front() == 13;
                    const bool reversals = g_selected_modes.size() == 1 && g_selected_modes.front() == 12;
                    auto path=std::filesystem::path(g_exe_dir).parent_path().parent_path()/L"reports"/
                        (mtf ? L"mtf_pullback_2026-09-09.html" : reversals ? L"trend_reversal_2026-09-08.html" : L"ev_patterns_2026-09-05.html");
                    if (std::filesystem::exists(path)) ShellExecuteW(hwnd,L"open",path.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
                    else MessageBoxW(hwnd,L"Отчёт появится после завершения research/ev_pattern_study.py.",L"Исследование EV",MB_OK|MB_ICONINFORMATION);
                    return 0;
                }
                case IDC_HISTORY:
                    if (HIWORD(wparam) == BN_CLICKED) OpenHistory();
                    return 0;
                case IDC_ANALYZE:
                    StartAnalysis();
                    return 0;
                case IDC_SYMBOL_PICKER:
                    OpenSymbolPicker();
                    return 0;
                case IDC_ADD_BASKET:
                    AddCheckedResultsToBasket();
                    if (g_basket_list) {
                        FillBasketList();
                    }
                    return 0;
                case IDC_OPEN_BASKET:
                    OpenBasketWindow();
                    return 0;
                case IDC_AUTOTRADE:
                    StartAutotradeCheck();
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
        }

        case WM_NOTIFY:
            if (reinterpret_cast<NMHDR*>(lparam)->idFrom == IDC_RESULTS && reinterpret_cast<NMHDR*>(lparam)->code == NM_CUSTOMDRAW) {
                auto* draw=reinterpret_cast<NMLVCUSTOMDRAW*>(lparam);
                if (draw->nmcd.dwDrawStage==CDDS_PREPAINT) return CDRF_NOTIFYITEMDRAW;
                if (draw->nmcd.dwDrawStage==CDDS_ITEMPREPAINT) return CDRF_NOTIFYSUBITEMDRAW;
                if (draw->nmcd.dwDrawStage==(CDDS_ITEMPREPAINT|CDDS_SUBITEM)) {
                    draw->clrTextBk=(draw->nmcd.dwItemSpec%2)?RGB(246,249,253):RGB(255,255,255);
                    draw->clrText=RGB(36,53,77);
                    auto index=static_cast<size_t>(draw->nmcd.lItemlParam);
                    int col=draw->iSubItem;
                    if (index<g_all_rows.size() && (col==16||col==17||col==19) && col<static_cast<int>(g_all_rows[index].fields.size())) {
                        double value=0.;
                        if (TryParseNumber(g_all_rows[index].fields[col],&value))
                            draw->clrText=value>0?RGB(12,125,93):value<0?RGB(190,53,62):RGB(98,112,132);
                    }
                    return CDRF_NEWFONT;
                }
            }
            if (reinterpret_cast<NMHDR*>(lparam)->idFrom == IDC_RESULTS && reinterpret_cast<NMHDR*>(lparam)->code == LVN_GETEMPTYMARKUP) {
                auto* markup=reinterpret_cast<NMLVEMPTYMARKUP*>(lparam);
                markup->dwFlags=EMF_CENTERED;
                wcscpy_s(markup->szMarkup,L"Здесь появятся кандидаты\nВыберите инструменты и нажмите «Найти кандидатов».\nГотовый рейтинг доступен в «Результаты исследования EV».");
                return TRUE;
            }
            if (reinterpret_cast<NMHDR*>(lparam)->hwndFrom == ListView_GetHeader(g_results)) {
                PostMessageW(hwnd, WM_LAYOUT_FILTERS, 0, 0);
            }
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

        case WM_TOOL_DONE: {
            std::unique_ptr<ToolPayload> payload(reinterpret_cast<ToolPayload*>(lparam));
            FinishTool(std::move(payload));
            return 0;
        }

        case WM_AUTOTRADE_DONE: {
            std::unique_ptr<AutotradePayload> payload(reinterpret_cast<AutotradePayload*>(lparam));
            FinishAutotradeCycle(std::move(payload));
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
    g_last_settings_path = (std::filesystem::path(g_data_dir) / L"latest_settings.json").wstring();
    g_basket_path = (std::filesystem::path(g_data_dir) / L"basket.json").wstring();
    g_autotrade_status_path = (std::filesystem::path(g_data_dir) / L"autotrade_status.csv").wstring();
    g_autotrade_pnl_path = (std::filesystem::path(g_data_dir) / L"autotrade_pnl.csv").wstring();
    EnsureResultHeaders();
}

void InitFonts() {
    g_font = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_font_bold = CreateFontW(-16, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_font_title = CreateFontW(-30, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    g_brush_window = CreateSolidBrush(RGB(243, 246, 250));
    g_brush_panel = CreateSolidBrush(RGB(255, 255, 255));
    g_brush_edit = CreateSolidBrush(RGB(255, 255, 255));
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
        1480,
        920,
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
        if (g_mode_picker && IsDialogMessageW(g_mode_picker, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    Cleanup();
    return static_cast<int>(msg.wParam);
}
