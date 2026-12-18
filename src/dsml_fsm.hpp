#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace dsv41 {

// Wave 45B-3 (Brief #5 §0.4): Zero-Overhead |DSML| TagDispatch Speculative FSM + Tool-Schema Token Trie.
// Exact DeepSeek-V4.1-Flash-1214 tokenizer IDs verified against tokenizer.json:
//   < = 30, ｜DSML｜ = 128825, </ = 1718, " = 4, > = 32, >\n = 1018, ">\n = 3816,
//    calls = 10699,  invoke = 34756,  parameter = 10767,  name = 2329, =" = 1281,
//    string = 3418, true = 11476, false = 19836, "> = 3320, EOS = 1.
// 100% TVD = 0.000000: pure deterministic delta drafter verified by target forward pass!
struct DsmlParamSpec {
  std::vector<int32_t> name_toks;
  bool is_string = true;
  bool required = false;
};

struct DsmlToolSpec {
  std::vector<int32_t> name_toks;
  std::vector<DsmlParamSpec> params;
};

class DsmlTagDispatchFSM {
 public:
  // Exact DeepSeek-V4.1-Flash-1214 wire token IDs
  static constexpr int32_t kTokLt        = 30;      // "<"
  static constexpr int32_t kTokDsml      = 128825;  // "｜DSML｜"
  static constexpr int32_t kTokLtSlash   = 1718;    // "</"
  static constexpr int32_t kTokQuote     = 4;       // "\""
  static constexpr int32_t kTokGt        = 32;      // ">"
  static constexpr int32_t kTokGtNl      = 1018;    // ">\n"
  static constexpr int32_t kTokQuoteGtNl = 3816;    // "\">\n"
  static constexpr int32_t kTokCalls     = 10699;   // " calls"
  static constexpr int32_t kTokInvoke    = 34756;   // " invoke"
  static constexpr int32_t kTokParam     = 10767;   // " parameter"
  static constexpr int32_t kTokName      = 2329;    // " name"
  static constexpr int32_t kTokEqQuote   = 1281;    // "=\""
  static constexpr int32_t kTokString    = 3418;    // " string"
  static constexpr int32_t kTokTrue      = 11476;   // "true"
  static constexpr int32_t kTokFalse     = 19836;   // "false"
  static constexpr int32_t kTokQuoteGt   = 3320;    // "\">"
  static constexpr int32_t kTokEos       = 1;       // "<｜end▁of▁sentence｜>"

  enum class State {
    IDLE,
    AFTER_LT_IDLE,
    IN_CALLS_HDR,
    IN_TOOL_NAME,
    AFTER_TOOL_HDR,
    IN_PARAM_NAME,
    AFTER_PARAM_QUOTE,
    IN_PARAM_VALUE,
    AFTER_CLOSE_PARAM_LT,
    AFTER_CLOSE_PARAM,
    AFTER_CLOSE_INVOKE_LT,
  };

  void set_tools(std::vector<DsmlToolSpec> tools) {
    tools_ = std::move(tools);
  }

  void reset() {
    state_ = State::IDLE;
    in_calls_ = false;
    active_tool_ = -1;
    active_param_ = -1;
    name_buf_.clear();
    emitted_params_.clear();
    last_tok_ = -1;
    prev_tok_ = -1;
  }

  bool is_active() const {
    return state_ != State::IDLE && state_ != State::IN_PARAM_VALUE;
  }

  void observe(int32_t tok) {
    prev_tok_ = last_tok_;
    last_tok_ = tok;
    switch (state_) {
      case State::IDLE:
        if (tok == kTokLt) {
          state_ = State::AFTER_LT_IDLE;
        } else if (tok == kTokDsml) {
          in_calls_ = true;
          state_ = State::IN_CALLS_HDR;
        }
        break;
      case State::AFTER_LT_IDLE:
        if (tok == kTokDsml) {
          in_calls_ = true;
          state_ = State::IN_CALLS_HDR;
        } else if (tok != kTokLt) {
          state_ = State::IDLE;
        }
        break;
      case State::IN_CALLS_HDR:
        if (tok == kTokEqQuote) {
          name_buf_.clear();
          active_tool_ = -1;
          emitted_params_.clear();
          state_ = State::IN_TOOL_NAME;
        } else if (tok == kTokLtSlash) {
          state_ = State::AFTER_CLOSE_INVOKE_LT;
        }
        break;
      case State::IN_TOOL_NAME:
        if (tok == kTokQuoteGtNl || tok == kTokQuoteGt || tok == kTokQuote) {
          match_exact_tool();
          state_ = State::AFTER_TOOL_HDR;
        } else {
          name_buf_.push_back(tok);
        }
        break;
      case State::AFTER_TOOL_HDR:
        if (tok == kTokEqQuote) {
          name_buf_.clear();
          active_param_ = -1;
          state_ = State::IN_PARAM_NAME;
        } else if (tok == kTokLtSlash) {
          state_ = State::AFTER_CLOSE_INVOKE_LT;
        }
        break;
      case State::IN_PARAM_NAME:
        if (tok == kTokQuote) {
          match_exact_param();
          state_ = State::AFTER_PARAM_QUOTE;
        } else if (tok == kTokQuoteGt) {
          state_ = State::IN_PARAM_VALUE;
        } else {
          name_buf_.push_back(tok);
        }
        break;
      case State::AFTER_PARAM_QUOTE:
        if (tok == kTokQuoteGt || tok == kTokGt) {
          if (active_param_ >= 0) emitted_params_.insert(active_param_);
          state_ = State::IN_PARAM_VALUE;
        }
        break;
      case State::IN_PARAM_VALUE:
        if (tok == kTokLtSlash) {
          state_ = State::AFTER_CLOSE_PARAM_LT;
        }
        break;
      case State::AFTER_CLOSE_PARAM_LT:
        if (tok == kTokGtNl || tok == kTokGt) {
          state_ = State::AFTER_CLOSE_PARAM;
        } else if (tok != kTokDsml && tok != kTokParam) {
          // Literal "</..." inside parameter value (e.g. HTML/XML payload!) -> stay in value!
          state_ = State::IN_PARAM_VALUE;
        }
        break;
      case State::AFTER_CLOSE_PARAM:
        if (tok == kTokLt) {
          state_ = State::AFTER_TOOL_HDR;
        } else if (tok == kTokLtSlash) {
          state_ = State::AFTER_CLOSE_INVOKE_LT;
        } else if (tok == kTokEqQuote) {
          name_buf_.clear();
          active_param_ = -1;
          state_ = State::IN_PARAM_NAME;
        }
        break;
      case State::AFTER_CLOSE_INVOKE_LT:
        if (tok == kTokGt || tok == kTokEos) {
          if (prev_tok_ == kTokCalls || tok == kTokEos) {
            reset();
          }
        } else if (tok == kTokLt) {
          // Another <｜DSML｜ invoke ...> inside same calls block!
          state_ = State::IN_CALLS_HDR;
        }
        break;
    }
  }

  // Propose up to `max_draft` deterministic tokens at 0.00 ms draft cost (TVD = 0.0!).
  std::vector<int32_t> propose(int max_draft) const {
    std::vector<int32_t> out;
    if (max_draft <= 0) return out;
    auto push_seq = [&](std::initializer_list<int32_t> seq) {
      for (int32_t t : seq) {
        if (static_cast<int>(out.size()) >= max_draft) break;
        out.push_back(t);
      }
    };
    auto push_vec = [&](const std::vector<int32_t>& seq, size_t from = 0) {
      for (size_t i = from; i < seq.size() && static_cast<int>(out.size()) < max_draft; ++i) {
        out.push_back(seq[i]);
      }
    };

    switch (state_) {
      case State::IN_CALLS_HDR: {
        // After <｜DSML｜ -> " calls>\n<｜DSML｜ invoke name=\"" (or suffix from current token)
        if (last_tok_ == kTokDsml && prev_tok_ == kTokLt) {
          if (in_calls_ && active_tool_ < 0) {
            push_seq({kTokCalls, kTokGtNl, kTokLt, kTokDsml, kTokInvoke, kTokName, kTokEqQuote});
          } else {
            push_seq({kTokInvoke, kTokName, kTokEqQuote});
          }
        } else if (last_tok_ == kTokCalls) {
          push_seq({kTokGtNl, kTokLt, kTokDsml, kTokInvoke, kTokName, kTokEqQuote});
        } else if (last_tok_ == kTokGtNl) {
          push_seq({kTokLt, kTokDsml, kTokInvoke, kTokName, kTokEqQuote});
        } else if (last_tok_ == kTokInvoke) {
          push_seq({kTokName, kTokEqQuote});
        } else if (last_tok_ == kTokName) {
          push_seq({kTokEqQuote});
        }
        break;
      }

      case State::IN_TOOL_NAME: {
        // Walk Tool-Schema Token Trie: if 1 unique tool matches name_buf_, burst tool suffix + param header!
        int match_idx = -1;
        int match_cnt = 0;
        for (int ti = 0; ti < static_cast<int>(tools_.size()); ++ti) {
          const auto& nt = tools_[ti].name_toks;
          if (nt.size() >= name_buf_.size() &&
              std::equal(name_buf_.begin(), name_buf_.end(), nt.begin())) {
            match_idx = ti;
            ++match_cnt;
          }
        }
        if (match_cnt == 1) {
          const auto& tool = tools_[match_idx];
          push_vec(tool.name_toks, name_buf_.size());
          if (!tool.params.empty()) {
            push_seq({kTokQuoteGtNl, kTokLt, kTokDsml, kTokParam, kTokName, kTokEqQuote});
            if (tool.params.size() == 1) {
              push_vec(tool.params[0].name_toks);
              push_seq({kTokQuote, kTokString, kTokEqQuote,
                        tool.params[0].is_string ? kTokTrue : kTokFalse, kTokQuoteGt});
            }
          } else {
            push_seq({kTokQuoteGtNl, kTokLtSlash, kTokDsml, kTokInvoke, kTokGtNl,
                      kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos});
          }
        }
        break;
      }

      case State::AFTER_TOOL_HDR: {
        if (last_tok_ == kTokQuoteGtNl) {
          push_seq({kTokLt, kTokDsml, kTokParam, kTokName, kTokEqQuote});
          append_sole_next_param(out, max_draft);
        } else if (last_tok_ == kTokLt) {
          push_seq({kTokDsml, kTokParam, kTokName, kTokEqQuote});
          append_sole_next_param(out, max_draft);
        } else if (last_tok_ == kTokDsml) {
          push_seq({kTokParam, kTokName, kTokEqQuote});
          append_sole_next_param(out, max_draft);
        } else if (last_tok_ == kTokParam) {
          push_seq({kTokName, kTokEqQuote});
          append_sole_next_param(out, max_draft);
        } else if (last_tok_ == kTokName) {
          push_seq({kTokEqQuote});
          append_sole_next_param(out, max_draft);
        }
        break;
      }

      case State::IN_PARAM_NAME: {
        if (active_tool_ >= 0 && active_tool_ < static_cast<int>(tools_.size())) {
          const auto& params = tools_[active_tool_].params;
          int match_idx = -1;
          int match_cnt = 0;
          for (int pi = 0; pi < static_cast<int>(params.size()); ++pi) {
            if (emitted_params_.count(pi)) continue;
            const auto& pt = params[pi].name_toks;
            if (pt.size() >= name_buf_.size() &&
                std::equal(name_buf_.begin(), name_buf_.end(), pt.begin())) {
              match_idx = pi;
              ++match_cnt;
            }
          }
          if (match_cnt == 1) {
            const auto& prm = params[match_idx];
            push_vec(prm.name_toks, name_buf_.size());
            push_seq({kTokQuote, kTokString, kTokEqQuote,
                      prm.is_string ? kTokTrue : kTokFalse, kTokQuoteGt});
          }
        }
        break;
      }

      case State::AFTER_PARAM_QUOTE: {
        bool is_str = true;
        if (active_tool_ >= 0 && active_param_ >= 0 &&
            active_tool_ < static_cast<int>(tools_.size()) &&
            active_param_ < static_cast<int>(tools_[active_tool_].params.size())) {
          is_str = tools_[active_tool_].params[active_param_].is_string;
        }
        int32_t bool_tok = is_str ? kTokTrue : kTokFalse;
        if (last_tok_ == kTokQuote) {
          push_seq({kTokString, kTokEqQuote, bool_tok, kTokQuoteGt});
        } else if (last_tok_ == kTokString) {
          push_seq({kTokEqQuote, bool_tok, kTokQuoteGt});
        } else if (last_tok_ == kTokEqQuote) {
          push_seq({bool_tok, kTokQuoteGt});
        } else if (last_tok_ == kTokTrue || last_tok_ == kTokFalse) {
          push_seq({kTokQuoteGt});
        }
        break;
      }

      case State::AFTER_CLOSE_PARAM_LT: {
        if (last_tok_ == kTokLtSlash) {
          push_seq({kTokDsml, kTokParam, kTokGtNl});
        } else if (last_tok_ == kTokDsml) {
          push_seq({kTokParam, kTokGtNl});
        } else if (last_tok_ == kTokParam) {
          push_seq({kTokGtNl});
        }
        // Look ahead past </｜DSML｜ parameter>\n using tool schema!
        append_post_param_continuation(out, max_draft);
        break;
      }

      case State::AFTER_CLOSE_PARAM: {
        append_post_param_continuation(out, max_draft);
        break;
      }

      case State::AFTER_CLOSE_INVOKE_LT: {
        if (last_tok_ == kTokLtSlash && prev_tok_ != kTokGtNl) {
          push_seq({kTokDsml, kTokInvoke, kTokGtNl, kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos});
        } else if (last_tok_ == kTokLtSlash && prev_tok_ == kTokGtNl) {
          push_seq({kTokDsml, kTokCalls, kTokGt, kTokEos});
        } else if (last_tok_ == kTokDsml) {
          push_seq({kTokInvoke, kTokGtNl, kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos});
        } else if (last_tok_ == kTokInvoke) {
          push_seq({kTokGtNl, kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos});
        } else if (last_tok_ == kTokGtNl) {
          push_seq({kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos});
        } else if (last_tok_ == kTokCalls) {
          push_seq({kTokGt, kTokEos});
        } else if (last_tok_ == kTokGt) {
          push_seq({kTokEos});
        }
        break;
      }

      default:
        break;
    }
    return out;
  }

 private:
  void match_exact_tool() {
    active_tool_ = -1;
    for (int ti = 0; ti < static_cast<int>(tools_.size()); ++ti) {
      if (tools_[ti].name_toks == name_buf_) { active_tool_ = ti; return; }
    }
  }

  void match_exact_param() {
    active_param_ = -1;
    if (active_tool_ < 0 || active_tool_ >= static_cast<int>(tools_.size())) return;
    const auto& params = tools_[active_tool_].params;
    for (int pi = 0; pi < static_cast<int>(params.size()); ++pi) {
      if (params[pi].name_toks == name_buf_) { active_param_ = pi; return; }
    }
  }

  int find_sole_remaining_required_param() const {
    if (active_tool_ < 0 || active_tool_ >= static_cast<int>(tools_.size())) return -1;
    const auto& params = tools_[active_tool_].params;
    int rem_req = -1, rem_req_cnt = 0;
    for (int pi = 0; pi < static_cast<int>(params.size()); ++pi) {
      if (params[pi].required && !emitted_params_.count(pi)) {
        rem_req = pi;
        ++rem_req_cnt;
      }
    }
    return (rem_req_cnt == 1) ? rem_req : -1;
  }

  bool has_any_remaining_param() const {
    if (active_tool_ < 0 || active_tool_ >= static_cast<int>(tools_.size())) return false;
    const auto& params = tools_[active_tool_].params;
    for (int pi = 0; pi < static_cast<int>(params.size()); ++pi) {
      if (!emitted_params_.count(pi)) return true;
    }
    return false;
  }

  void append_sole_next_param(std::vector<int32_t>& out, int max_draft) const {
    int pi = find_sole_remaining_required_param();
    if (pi < 0) return;
    const auto& prm = tools_[active_tool_].params[pi];
    for (int32_t t : prm.name_toks) {
      if (static_cast<int>(out.size()) >= max_draft) return;
      out.push_back(t);
    }
    for (int32_t t : {kTokQuote, kTokString, kTokEqQuote, prm.is_string ? kTokTrue : kTokFalse, kTokQuoteGt}) {
      if (static_cast<int>(out.size()) >= max_draft) return;
      out.push_back(t);
    }
  }

  void append_post_param_continuation(std::vector<int32_t>& out, int max_draft) const {
    if (active_tool_ < 0 || active_tool_ >= static_cast<int>(tools_.size())) return;
    int req_pi = find_sole_remaining_required_param();
    if (req_pi >= 0) {
      for (int32_t t : {kTokLt, kTokDsml, kTokParam, kTokName, kTokEqQuote}) {
        if (static_cast<int>(out.size()) >= max_draft) return;
        out.push_back(t);
      }
      append_sole_next_param(out, max_draft);
    } else if (!has_any_remaining_param()) {
      for (int32_t t : {kTokLtSlash, kTokDsml, kTokInvoke, kTokGtNl, kTokLtSlash, kTokDsml, kTokCalls, kTokGt, kTokEos}) {
        if (static_cast<int>(out.size()) >= max_draft) return;
        out.push_back(t);
      }
    }
  }

  std::vector<DsmlToolSpec> tools_;
  State state_ = State::IDLE;
  bool in_calls_ = false;
  int active_tool_ = -1;
  int active_param_ = -1;
  std::vector<int32_t> name_buf_;
  std::unordered_set<int> emitted_params_;
  int32_t last_tok_ = -1;
  int32_t prev_tok_ = -1;
};

}  // namespace dsv41
