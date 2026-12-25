// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/json_schema.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace tikau {

namespace {

// ---- A small JSON reader, for the schema.
struct Json {
  enum Type { Null, Bool, Number, String, Array, Object } type = Null;
  bool b = false;
  std::string s;  // String: its text. Number: as written
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> members;
  const Json* get(const char* k) const {
    for (const auto& m : members)
      if (m.first == k) return &m.second;
    return nullptr;
  }
};

void put_utf8(uint32_t c, std::string* out) {
  if (c < 0x80) out->push_back(static_cast<char>(c));
  else if (c < 0x800) *out += {static_cast<char>(0xC0 | c >> 6), static_cast<char>(0x80 | (c & 63))};
  else if (c < 0x10000) *out += {static_cast<char>(0xE0 | c >> 12), static_cast<char>(0x80 | (c >> 6 & 63)), static_cast<char>(0x80 | (c & 63))};
  else *out += {static_cast<char>(0xF0 | c >> 18), static_cast<char>(0x80 | (c >> 12 & 63)), static_cast<char>(0x80 | (c >> 6 & 63)), static_cast<char>(0x80 | (c & 63))};
}

class Reader {
 public:
  explicit Reader(const std::string& s) : s_(s) {}
  bool read(Json* out) { return value(out, 0) && (space(), i_ == s_.size()); }
  size_t at() const { return i_; }

 private:
  void space() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  bool eat(char c) {
    space();
    if (i_ >= s_.size() || s_[i_] != c) return false;
    ++i_;
    return true;
  }
  bool word(const char* w) {
    const size_t n = std::char_traits<char>::length(w);
    if (s_.compare(i_, n, w) != 0) return false;
    i_ += n;
    return true;
  }
  bool hex4(uint32_t* v) {
    if (s_.size() - i_ < 4) return false;
    *v = 0;
    for (int k = 0; k < 4; ++k, ++i_) {
      const char c = s_[i_];
      const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
      if (d < 0) return false;
      *v = *v << 4 | static_cast<uint32_t>(d);
    }
    return true;
  }
  bool string(std::string* out) {
    if (!eat('"')) return false;
    while (i_ < s_.size() && s_[i_] != '"') {
      if (static_cast<unsigned char>(s_[i_]) < 0x20) return false;
      if (s_[i_] != '\\') {
        out->push_back(s_[i_++]);
        continue;
      }
      if (++i_ >= s_.size()) return false;
      const char c = s_[i_++];
      static const char kNames[] = "\"\\/bfnrt", kMeant[] = "\"\\/\b\f\n\r\t";
      const char* p = c ? std::strchr(kNames, c) : nullptr;
      if (p) {
        out->push_back(kMeant[p - kNames]);
      } else if (c == 'u') {
        uint32_t v, w;
        if (!hex4(&v)) return false;
        if (v >= 0xD800 && v < 0xDC00) {
          if (!word("\\u") || !hex4(&w) || w < 0xDC00 || w > 0xDFFF) return false;
          v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00);
        }
        put_utf8(v, out);
      } else {
        return false;
      }
    }
    return eat('"');
  }
  bool value(Json* o, int depth) {
    space();
    if (depth > 64 || i_ >= s_.size()) return false;
    const char c = s_[i_];
    if (c == '"') {
      o->type = Json::String;
      return string(&o->s);
    }
    if (c == '{') {
      o->type = Json::Object;
      ++i_;
      if (eat('}')) return true;
      do {
        std::string k;
        Json v;
        space();
        if (!string(&k) || !eat(':') || !value(&v, depth + 1)) return false;
        o->members.emplace_back(std::move(k), std::move(v));
      } while (eat(','));
      return eat('}');
    }
    if (c == '[') {
      o->type = Json::Array;
      ++i_;
      if (eat(']')) return true;
      do {
        o->items.emplace_back();
        if (!value(&o->items.back(), depth + 1)) return false;
      } while (eat(','));
      return eat(']');
    }
    if (word("true") || word("false")) {
      o->type = Json::Bool;
      o->b = c == 't';
      return true;
    }
    if (word("null")) return true;
    o->type = Json::Number;
    while (i_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[i_])) || std::char_traits<char>::find("+-.eE", 5, s_[i_]))) o->s.push_back(s_[i_++]);
    if (o->s.empty() || !(std::isdigit(static_cast<unsigned char>(o->s[0])) || o->s[0] == '-')) return false;
    char* end = nullptr;
    std::strtod(o->s.c_str(), &end);
    return !*end && std::isdigit(static_cast<unsigned char>(o->s.back()));
  }
  const std::string& s_;
  size_t i_ = 0;
};

// How a value is written: compact, with one space after ',' and ':'.
void write_string(const std::string& s, std::string* out) {
  out->push_back('"');
  for (char c : s) {
    const auto u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') *out += {'\\', c};
    else if (c == '\n') *out += "\\n";
    else if (c == '\t') *out += "\\t";
    else if (u < 0x20) *out += {'\\', 'u', '0', '0', "0123456789abcdef"[u >> 4], "0123456789abcdef"[u & 15]};
    else out->push_back(c);
  }
  out->push_back('"');
}
void write(const Json& j, std::string* out) {
  switch (j.type) {
    case Json::Null: *out += "null"; break;
    case Json::Bool: *out += j.b ? "true" : "false"; break;
    case Json::Number: *out += j.s; break;
    case Json::String: write_string(j.s, out); break;
    case Json::Array:
      out->push_back('[');
      for (size_t i = 0; i < j.items.size(); ++i) {
        if (i) *out += ", ";
        write(j.items[i], out);
      }
      out->push_back(']');
      break;
    case Json::Object:
      out->push_back('{');
      for (size_t i = 0; i < j.members.size(); ++i) {
        if (i) *out += ", ";
        write_string(j.members[i].first, out);
        *out += ": ";
        write(j.members[i].second, out);
      }
      out->push_back('}');
  }
}

}  // namespace

struct SchemaCompiler {
  using Op = Grammar::Op;
  Grammar g;
  const Json* root = nullptr;
  std::string err;
  std::map<std::string, int> subs;  // where each called part starts
  static constexpr size_t kMostCode = 200000;

  int here() const { return static_cast<int>(g.code_.size()); }
  int emit(Op op, int a = 0, int b = 0) {
    if (g.code_.size() >= kMostCode) {
      if (err.empty()) err = "the schema is too large";
      return 0;
    }
    g.code_.push_back({op, a, b});
    return here() - 1;
  }
  void set(const std::bitset<256>& s) {
    size_t i = 0;
    while (i < g.sets_.size() && g.sets_[i] != s) ++i;
    if (i == g.sets_.size()) g.sets_.push_back(s);
    emit(Op::Byte, static_cast<int>(i));
  }
  void range(int lo, int hi) {
    std::bitset<256> s;
    for (int c = lo; c <= hi; ++c) s.set(static_cast<size_t>(c));
    set(s);
  }
  void any_of(const char* chars) {
    std::bitset<256> s;
    for (; *chars; ++chars) s.set(static_cast<unsigned char>(*chars));
    set(s);
  }
  void text(const std::string& t) {
    for (char c : t) {
      std::bitset<256> s;
      s.set(static_cast<unsigned char>(c));
      set(s);
    }
  }
  template <class F> void maybe(F f) {
    const int s = emit(Op::Split);
    f();
    g.code_[static_cast<size_t>(s)].a = s + 1;
    g.code_[static_cast<size_t>(s)].b = here();
  }
  template <class F> void any_number(F f) {
    const int s = emit(Op::Split);
    f();
    emit(Op::Jump, s);
    g.code_[static_cast<size_t>(s)].a = s + 1;
    g.code_[static_cast<size_t>(s)].b = here();
  }
  // at least lo, at most hi (-1: no limit); a repetition starts with a byte.
  template <class F> void times(int64_t lo, int64_t hi, F f) {
    for (int64_t i = 0; i < lo && err.empty(); ++i) f(i);
    if (hi < 0) {
      any_number([&] { f(std::max<int64_t>(lo, 1)); });
      return;
    }
    std::vector<int> outs;
    for (int64_t i = lo; i < hi && err.empty(); ++i) {
      outs.push_back(emit(Op::Split, here() + 1));
      f(i);
    }
    for (int s : outs) g.code_[static_cast<size_t>(s)].b = here();
  }
  template <class F> void choice(size_t n, F f) {
    std::vector<int> ends;
    for (size_t i = 0; i < n; ++i) {
      if (i + 1 < n) {
        const int s = emit(Op::Split);
        f(i);
        ends.push_back(emit(Op::Jump));
        g.code_[static_cast<size_t>(s)].a = s + 1;
        g.code_[static_cast<size_t>(s)].b = here();
      } else {
        f(i);
      }
    }
    for (int e : ends) g.code_[static_cast<size_t>(e)].a = here();
  }

  void character() {
    choice(5, [&](size_t i) {
      if (i == 0) {
        std::bitset<256> s;
        for (size_t c = 0x20; c < 0x7F; ++c) s.set(c, c != '"' && c != '\\');
        set(s);
      } else if (i == 1) {
        range(0xC2, 0xDF), range(0x80, 0xBF);
      } else if (i == 2) {
        // Not the ranges UTF-8 forbids: overlong forms, surrogates.
        choice(4, [&](size_t k) {
          if (k == 0) range(0xE0, 0xE0), range(0xA0, 0xBF);
          else if (k == 1) range(0xE1, 0xEC), range(0x80, 0xBF);
          else if (k == 2) range(0xED, 0xED), range(0x80, 0x9F);
          else range(0xEE, 0xEF), range(0x80, 0xBF);
          range(0x80, 0xBF);
        });
      } else if (i == 3) {
        choice(3, [&](size_t k) {
          if (k == 0) range(0xF0, 0xF0), range(0x90, 0xBF);
          else if (k == 1) range(0xF1, 0xF3), range(0x80, 0xBF);
          else range(0xF4, 0xF4), range(0x80, 0x8F);
          range(0x80, 0xBF), range(0x80, 0xBF);
        });
      } else {
        text("\\");
        any_of("\"\\/bfnrt");  // no \u: the characters themselves are allowed, and small models write broken pairs
      }
    });
  }
  void string(int64_t lo, int64_t hi) {
    text("\"");
    if (lo == 0 && hi < 0) call("#string", [&] { any_number([&] { character(); }); });
    else times(lo, hi, [&](int64_t) { call("#char", [&] { character(); }); });
    text("\"");
  }
  // ---- pattern: a regular expression for the whole string. Its parts are written as they are read; a part that repeats is read
  // again for each time.
  bool bad_pattern(const std::string& what) {
    if (err.empty()) err = "schema: pattern: " + what;
    return false;
  }
  // The end of the piece that starts at i: a character, an escape, a [class] or a (group).
  size_t piece_end(const std::string& p, size_t i, size_t end) {
    const auto c = static_cast<unsigned char>(p[i]);
    if (c == '\\') return i + 1 < end ? i + 2 : (bad_pattern("ends with a backslash"), end);
    if (c == '[') {
      for (size_t k = i + 1; k < end; ++k) {
        if (p[k] == '\\') ++k;
        else if (p[k] == ']' && k > i + 1 + (p[i + 1] == '^')) return k + 1;
      }
      return bad_pattern("[ without ]"), end;
    }
    if (c == '(') {
      for (size_t k = i + 1; k < end; k = piece_end(p, k, end))
        if (p[k] == ')') return k + 1;
      return bad_pattern("( without )"), end;
    }
    return std::min(end, i + (c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4));
  }
  static bool named_class(char c, std::bitset<256>* s) {
    if (c == 's') return s->set(' '), true;
    if (c != 'd' && c != 'w') return false;
    for (size_t k = '0'; k <= '9'; ++k) s->set(k);
    if (c == 'w') {
      s->set('_');
      for (size_t k = 0; k < 26; ++k) s->set('a' + k).set('A' + k);
    }
    return true;
  }
  void char_class(const std::string& p, size_t i, size_t end) {
    const bool negated = p[i] == '^';
    std::bitset<256> s;
    int before = -1;  // the character a range may start with
    for (i += negated; i < end; ++i) {
      const bool range = p[i] == '-' && before >= 0 && i + 1 < end;
      if (range) ++i;
      const bool escaped = p[i] == '\\';
      if (escaped) ++i;
      const auto c = static_cast<unsigned char>(p[i]);
      if (escaped && std::isalnum(c)) {
        if (range || !named_class(p[i], &s)) return void(bad_pattern("\\" + std::string(1, p[i]) + " is not supported here"));
        before = -1;
        continue;
      }
      if (c >= 0x80) return void(bad_pattern("only ASCII characters in [ ]"));
      if (range && c < before) return void(bad_pattern("a range in [ ] runs backwards"));
      for (int k = range ? before : c; k <= c; ++k) s.set(static_cast<size_t>(k));
      before = range ? -1 : c;
    }
    std::bitset<256> plain;  // what a JSON string holds as it is; without the others the answer fits just as well
    for (size_t c = 0x20; c < 0x7F; ++c) plain.set(c, c != '"' && c != '\\');
    s = negated ? plain & ~s : plain & s;
    if (s.none()) return void(bad_pattern("[ ] leaves no character"));
    set(s);
  }
  void piece(const std::string& p, size_t i, size_t end) {
    const char c = p[i];
    if (c == '(') {
      if (p.compare(i + 1, 2, "?:") == 0) i += 2;
      else if (p[i + 1] == '?') return void(bad_pattern("(? is not supported"));
      return alternatives(p, i + 1, end - 1);
    }
    if (c == '[') return char_class(p, i + 1, end - 1);
    if (c == '.') return call("#char", [this] { character(); });
    if (c == '\\' && std::isalnum(static_cast<unsigned char>(p[i + 1]))) {
      std::bitset<256> s;
      if (!named_class(p[i + 1], &s)) return void(bad_pattern("\\" + std::string(1, p[i + 1]) + " is not supported"));
      return set(s);
    }
    if (std::strchr("^$*+?{", c)) return void(bad_pattern(std::string(1, c) + " is not supported here"));
    std::string t;
    write_string(p.substr(i + (c == '\\'), end - i - (c == '\\')), &t);
    text(t.substr(1, t.size() - 2));
  }
  void sequence(const std::string& p, size_t i, size_t end) {
    while (i < end && err.empty()) {
      const size_t e = piece_end(p, i, end);
      int64_t lo = 1, hi = 1;
      size_t next = e;
      if (next < end && std::strchr("*+?", p[next])) {
        lo = p[next] == '+';
        hi = p[next] == '?' ? 1 : -1;
        ++next;
      } else if (next < end && p[next] == '{') {
        const char* at = p.c_str() + next + 1;
        char* after = nullptr;
        lo = hi = std::strtol(at, &after, 10);
        bool ok = std::isdigit(static_cast<unsigned char>(*at));
        if (*after == ',') {
          at = after + 1;
          hi = *at == '}' ? -1 : std::strtol(at, &after, 10);
          if (*at == '}') after = const_cast<char*>(at);
          else ok = ok && std::isdigit(static_cast<unsigned char>(*at));
        }
        if (!ok || *after != '}' || lo > 10000 || hi > 10000 || (hi >= 0 && hi < lo)) return void(bad_pattern("cannot read the number of times in { }"));
        next = static_cast<size_t>(after - p.c_str()) + 1;
      }
      times(lo, hi, [&](int64_t) { piece(p, i, e); });
      i = next;
    }
  }
  void alternatives(const std::string& p, size_t i, size_t end) {
    std::vector<std::pair<size_t, size_t>> parts = {{i, end}};
    for (size_t k = i; k < end && err.empty(); k = piece_end(p, k, end))
      if (p[k] == '|') parts.back().second = k, parts.emplace_back(k + 1, end);
    if (err.empty()) choice(parts.size(), [&](size_t k) { sequence(p, parts[k].first, parts[k].second); });
  }
  void pattern(const std::string& p, const std::string& path) {
    // In JSON Schema a pattern may match anywhere in the string, which is hardly ever meant.
    const size_t n = p.size();
    if (n < 2 || p[0] != '^' || p[n - 1] != '$' || p[n - 2] == '\\') return fail(path, "a pattern must start with ^ and end with $");
    for (size_t k = 1; k < n - 1 && err.empty(); k = piece_end(p, k, n - 1))
      if (p[k] == '|') return fail(path, "put ( ) around the alternatives of a pattern: ^(a|b)$");
    if (p.find('\0') != std::string::npos) return fail(path, "a pattern cannot contain \\u0000");
    text("\"");
    if (err.empty()) sequence(p, 1, n - 1);
    text("\"");
  }

  void integer() {
    maybe([&] { text("-"); });
    choice(2, [&](size_t i) {
      if (i == 0) text("0");
      else range('1', '9'), times(0, 17, [&](int64_t) { range('0', '9'); });
    });
  }
  // The numbers from a to b, digits of the same length.
  void digits(const std::string& a, const std::string& b) {
    if (a.empty() || !err.empty()) return;
    const std::string a1 = a.substr(1), b1 = b.substr(1), low(a1.size(), '0'), high(a1.size(), '9');
    if (a == "0" + low && b == "9" + high) return times(static_cast<int64_t>(a.size()), static_cast<int64_t>(a.size()), [&](int64_t) { range('0', '9'); });
    if (a[0] == b[0]) {
      range(a[0], a[0]);
      return digits(a1, b1);
    }
    // The first digit of a, those in between, the first digit of b.
    const bool between = b[0] - a[0] > 1;
    choice(between ? 3 : 2, [&](size_t i) {
      if (i == 0) range(a[0], a[0]), digits(a1, high);
      else if (i == 1) range(b[0], b[0]), digits(low, b1);
      else range(a[0] + 1, b[0] - 1), digits(low, high);
    });
  }
  void integer_from_to(int64_t lo, int64_t hi) {  // 0 <= lo <= hi
    const std::string a = std::to_string(lo), b = std::to_string(hi);
    choice(b.size() - a.size() + 1, [&](size_t i) {
      const size_t n = a.size() + i;
      digits(i == 0 ? a : "1" + std::string(n - 1, '0'), n == b.size() ? b : std::string(n, '9'));
    });
  }
  void integer(int64_t lo, int64_t hi) {
    if (lo >= 0) return integer_from_to(lo, hi);
    auto negative = [&] { text("-"), integer_from_to(std::max<int64_t>(1, -hi), -lo); };
    if (hi < 0) return negative();
    choice(2, [&](size_t i) {
      if (i == 0) negative();
      else integer_from_to(0, hi);
    });
  }
  void number() {
    integer();
    maybe([&] { text("."), times(1, 12, [&](int64_t) { range('0', '9'); }); });
    maybe([&] {
      any_of("eE");
      maybe([&] { any_of("+-"); });
      times(1, 2, [&](int64_t) { range('0', '9'); });
    });
  }
  void any_value() {
    call("#any", [&] {
      choice(7, [&](size_t i) {
        if (i == 0) string(0, -1);
        else if (i == 1) number();
        else if (i == 2) text("true");
        else if (i == 3) text("false");
        else if (i == 4) text("null");
        else if (i == 5) array([&] { any_value(); }, 0, -1);
        else any_object();
      });
    });
  }
  void any_object() {
    text("{");
    maybe([&] {
      auto member = [&] { string(0, -1), text(":"), maybe([&] { text(" "); }), any_value(); };
      member();
      any_number([&] { comma(), member(); });
    });
    text("}");
  }
  void comma() { text(","), maybe([&] { text(" "); }); }
  template <class F> void array(F item, int64_t lo, int64_t hi) {
    text("[");
    auto items = [&] {
      item();
      times(std::max<int64_t>(lo, 1) - 1, hi < 0 ? -1 : hi - 1, [&](int64_t) { comma(), item(); });
    };
    if (hi != 0) {
      if (lo > 0) items();
      else maybe(items);
    }
    text("]");
  }

  // A part of its own, compiled when it is first called. Parts are written one after another: the ones asked for while another
  // is being written wait in `later`.
  std::vector<std::pair<std::string, std::function<void()>>> later;
  std::map<std::string, std::vector<int>> calls;
  template <class F> void call(const std::string& name, F f) {
    calls[name].push_back(emit(Op::Call));
    if (subs.emplace(name, -1).second) later.emplace_back(name, std::function<void()>(f));
  }
  // A schema inside the schema: written once, wherever it is used.
  void part(const Json& s, const std::string& path) {
    call("@" + std::to_string(reinterpret_cast<uintptr_t>(&s)), [this, &s, path] { schema(s, path); });
  }
  void write_later() {
    for (size_t i = 0; i < later.size() && err.empty(); ++i) {
      const std::string name = later[i].first;
      const std::function<void()> f = later[i].second;
      subs[name] = here();
      f();
      emit(Op::Return);
    }
    for (const auto& c : calls)
      for (int at : c.second) g.code_[static_cast<size_t>(at)].a = subs[c.first];
  }

  // Can a part call itself before it has written anything ({"$ref": "#"})? No text would ever fit, and following it would not end.
  bool runs_in_circles() const {
    std::map<int, int> state;  // of the parts: 1 being looked at, 2 fine
    std::function<bool(int)> circle = [&](int start) {
      int& st = state[start];
      if (st) return st == 1;
      st = 1;
      std::vector<int> open = {start};
      std::vector<bool> seen(g.code_.size());
      while (!open.empty()) {
        const int pc = open.back();
        open.pop_back();
        if (seen[static_cast<size_t>(pc)]) continue;
        seen[static_cast<size_t>(pc)] = true;
        const Grammar::Ins& i = g.code_[static_cast<size_t>(pc)];
        if (i.op == Op::Split) open.push_back(i.b);
        if (i.op == Op::Split || i.op == Op::Jump) open.push_back(i.a);
        if (i.op == Op::Call && circle(i.a)) return true;  // what follows a call follows at least a byte, or is one (strings)
      }
      state[start] = 2;
      return false;
    };
    return circle(0);
  }

  void fail(const std::string& path, const std::string& what) {
    if (err.empty()) err = "schema" + (path.empty() ? "" : " at " + path) + ": " + what;
  }
  int64_t count(const Json& s, const char* key, int64_t otherwise, const std::string& path) {
    const Json* v = s.get(key);
    if (!v) return otherwise;
    char* end = nullptr;
    const long long n = std::strtoll(v->s.c_str(), &end, 10);
    if (v->type != Json::Number || *end || n < 0 || n > 10000) fail(path, std::string(key) + " must be a whole number from 0 to 10000");
    return n;
  }

  // A limit of an integer. As many digits as integer() writes.
  int64_t limit(const Json& s, const char* key, int64_t otherwise, const std::string& path) {
    const Json* v = s.get(key);
    if (!v) return otherwise;
    char* end = nullptr;
    const long long n = std::strtoll(v->s.c_str(), &end, 10);
    if (v->type != Json::Number || *end || n > kMost || n < -kMost) {
      fail(path, std::string(key) + " must be a whole number of at most 18 digits");
      return otherwise;
    }
    return n;
  }
  static constexpr int64_t kMost = 999999999999999999;

  void schema(const Json& s, const std::string& path) {
    if (!err.empty()) return;
    if (s.type == Json::Bool && s.b) return any_value();
    if (s.type != Json::Object) return fail(path, "expected an object");
    static const char* const known[] = {"type", "properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "pattern", "enum", "const",
                                        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "anyOf", "oneOf", "$ref", "$defs", "definitions", "title", "description", "default", "examples", "$schema",
                                        "$id", "format", "additionalProperties"};
    for (const auto& m : s.members)
      if (std::none_of(std::begin(known), std::end(known), [&](const char* k) { return m.first == k; })) return fail(path, "\"" + m.first + "\" is not supported");
    if (const Json* a = s.get("additionalProperties"))
      if (a->type != Json::Bool || a->b) return fail(path, "additionalProperties can only be false");
    // These stand alone here; what is beside them would have to hold as well.
    for (const char* k : {"$ref", "const", "enum", "anyOf", "oneOf"})
      if (s.get(k))
        for (const char* other : {"$ref", "const", "enum", "anyOf", "oneOf", "type", "properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "pattern",
                                  "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
          if (k != std::string(other) && s.get(other) && !(other == std::string("type") && (k == std::string("enum") || k == std::string("const"))))
            return fail(path, std::string("\"") + other + "\" beside \"" + k + "\" is not supported");
    if (const Json* r = s.get("$ref")) {
      const Json* to = root;
      size_t at = 0;
      if (r->type != Json::String || (r->s != "#" && r->s.compare(0, 2, "#/") != 0)) return fail(path, "$ref must start with #/");
      for (at = 2; to && at <= r->s.size();) {
        const size_t e = std::min(r->s.find('/', at), r->s.size());
        to = to->get(r->s.substr(at, e - at).c_str());
        at = e + 1;
      }
      if (!to) return fail(path, "nothing at " + r->s);
      return part(*to, r->s);
    }
    if (const Json* c = s.get("const")) {
      std::string t;
      write(*c, &t);
      return text(t);
    }
    if (const Json* e = s.get("enum")) {
      if (e->type != Json::Array || e->items.empty()) return fail(path, "enum must be a list");
      return choice(e->items.size(), [&](size_t i) {
        std::string t;
        write(e->items[i], &t);
        text(t);
      });
    }
    for (const char* k : {"anyOf", "oneOf"})
      if (const Json* o = s.get(k)) {
        if (o->type != Json::Array || o->items.empty()) return fail(path, std::string(k) + " must be a list");
        return choice(o->items.size(), [&](size_t i) { schema(o->items[i], path + "/" + k + "/" + std::to_string(i)); });
      }
    const Json* t = s.get("type");
    if (!t && (s.get("properties") || s.get("required"))) return object(s, path);
    if (!t && s.get("items")) return typed("array", s, path);
    if (!t) {
      for (const char* k : {"minItems", "maxItems", "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
        if (s.get(k)) return fail(path, std::string(k) + " needs a type");
      return any_value();
    }
    if (t->type == Json::String) return typed(t->s, s, path);
    if (t->type != Json::Array || t->items.empty()) return fail(path, "type must be a name or a list of names");
    choice(t->items.size(), [&](size_t i) { typed(t->items[i].s, s, path); });
  }

  void typed(const std::string& t, const Json& s, const std::string& path) {
    if (t == "object") return s.get("properties") || s.get("required") || s.get("additionalProperties") ? object(s, path) : any_object();
    if (t == "string") {
      if (const Json* p = s.get("pattern")) {
        if (p->type != Json::String || s.get("minLength") || s.get("maxLength")) return fail(path, "pattern must be a string, without minLength and maxLength");
        return pattern(p->s, path);
      }
      const int64_t lo = count(s, "minLength", 0, path), hi = count(s, "maxLength", -1, path);
      if (hi >= 0 && hi < lo) return fail(path, "maxLength is under minLength");
      return string(lo, hi);
    }
    if (t == "integer") {
      const int64_t lo = std::max(limit(s, "minimum", -kMost, path), limit(s, "exclusiveMinimum", -kMost - 1, path) + 1);
      const int64_t hi = std::min(limit(s, "maximum", kMost, path), limit(s, "exclusiveMaximum", kMost + 1, path) - 1);
      if (lo > hi) return fail(path, "no whole number is within the limits");
      return lo == -kMost && hi == kMost ? integer() : integer(lo, hi);
    }
    if (t == "number") {
      for (const char* k : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
        if (s.get(k)) return fail(path, std::string("\"") + k + "\" is only supported for integers");
      return number();
    }
    if (t == "boolean") return choice(2, [&](size_t i) { text(i ? "false" : "true"); });
    if (t == "null") return text("null");
    if (t == "array") {
      const int64_t lo = count(s, "minItems", 0, path), hi = count(s, "maxItems", -1, path);
      if (hi >= 0 && hi < lo) return fail(path, "maxItems is under minItems");
      const Json* items = s.get("items");
      return array([&] {
        if (!items) any_value();
        else part(*items, path + "/items");
      }, lo, hi);
    }
    fail(path, "unknown type \"" + t + "\"");
  }

  void object(const Json& s, const std::string& path) {
    const Json* props = s.get("properties");
    const Json* req = s.get("required");
    if (!props || props->type != Json::Object) return fail(path, "an object needs properties");
    if (req && req->type != Json::Array) return fail(path, "required must be a list");
    const size_t n = props->members.size();
    std::vector<bool> must(n);
    for (size_t k = 0; req && k < req->items.size(); ++k) {
      size_t i = 0;
      while (i < n && props->members[i].first != req->items[k].s) ++i;
      if (i == n) return fail(path, "required property \"" + req->items[k].s + "\" is not described");
      must[i] = true;
    }
    // Two copies of the rest of the list: with nothing written yet (no comma before the next one), and after something.
    text("{");
    std::vector<int> to_after(n, -1);  // jumps from the first copy into the second, behind property i
    auto member = [&](size_t i) {
      std::string k;
      write_string(props->members[i].first, &k);
      text(k + ":");
      maybe([&] { text(" "); });
      part(props->members[i].second, path + "/" + props->members[i].first);
    };
    bool can_be_empty = true;
    for (size_t i = 0; i < n && can_be_empty && err.empty(); ++i) {
      const int split = must[i] ? -1 : emit(Op::Split);
      member(i);
      to_after[i] = emit(Op::Jump);
      if (split >= 0) {
        g.code_[static_cast<size_t>(split)].a = split + 1;
        g.code_[static_cast<size_t>(split)].b = here();
      } else {
        can_be_empty = false;
      }
    }
    const int empty = can_be_empty ? emit(Op::Jump) : -1;
    for (size_t i = 0; i < n && err.empty(); ++i) {
      if (i > 0) {
        if (must[i]) comma(), member(i);
        else maybe([&] { comma(), member(i); });
      }
      if (to_after[i] >= 0) g.code_[static_cast<size_t>(to_after[i])].a = here();
    }
    if (empty >= 0) g.code_[static_cast<size_t>(empty)].a = here();
    text("}");
  }
};

std::shared_ptr<const Grammar> Grammar::from_json_schema(const std::string& schema, std::string* err) {
  Json j;
  Reader r(schema);
  if (!r.read(&j)) {
    *err = "schema: not valid JSON near character " + std::to_string(r.at());
    return nullptr;
  }
  SchemaCompiler c;
  c.root = &j;
  c.schema(j, "");
  c.emit(Op::End);
  c.write_later();
  if (c.err.empty() && c.runs_in_circles()) c.err = "schema: a $ref leads back to itself";
  if (!c.err.empty()) {
    *err = c.err;
    return nullptr;
  }
  return std::make_shared<const Grammar>(std::move(c.g));
}

GrammarState::GrammarState(std::shared_ptr<const Grammar> g) : g_(std::move(g)) { reset(); }

void GrammarState::reset() {
  stacks_.assign(1, {-1, -1});
  stack_ids_.clear();
  Place p;
  follow(g_->start_, 0, &p);
  set(std::move(p));
}

// Go on to the next bytes without reading one.
void GrammarState::follow(int pc, int stack, Place* to) const {
  std::vector<Thread> open = {{pc, stack}}, seen;
  while (!open.empty()) {
    const Thread t = open.back();
    open.pop_back();
    const Grammar::Ins& i = g_->code_[static_cast<size_t>(t.first)];
    switch (i.op) {
      case Grammar::Op::Byte:
        if (std::find(to->threads.begin(), to->threads.end(), t) == to->threads.end()) to->threads.push_back(t);
        break;
      case Grammar::Op::Split:
        if (std::find(seen.begin(), seen.end(), t) != seen.end()) break;
        seen.push_back(t);
        open.push_back({i.b, t.second});
        open.push_back({i.a, t.second});
        break;
      case Grammar::Op::Jump: open.push_back({i.a, t.second}); break;
      case Grammar::Op::Call: {
        const std::pair<int, int> frame = {t.first + 1, t.second};
        const auto e = stack_ids_.emplace(frame, static_cast<int>(stacks_.size()));
        if (e.second) stacks_.push_back(frame);
        open.push_back({i.a, e.first->second});
        break;
      }
      case Grammar::Op::Return: {
        const std::pair<int, int> frame = stacks_[static_cast<size_t>(t.second)];
        open.push_back(frame);
        break;
      }
      case Grammar::Op::End: to->complete = true; break;
    }
  }
}

bool GrammarState::run(const std::string& bytes, Place* p) const {
  for (char ch : bytes) {
    const auto c = static_cast<unsigned char>(ch);
    Place q;
    for (const Thread& t : p->threads)
      if (g_->sets_[static_cast<size_t>(g_->code_[static_cast<size_t>(t.first)].a)][c]) follow(t.first + 1, t.second, &q);
    *p = std::move(q);
    if (p->threads.empty() && !p->complete) return false;
  }
  return true;
}

void GrammarState::set(Place p) {
  now_ = std::move(p.threads);
  complete_ = p.complete;
  next_.reset();
  for (const Thread& t : now_) next_ |= g_->sets_[static_cast<size_t>(g_->code_[static_cast<size_t>(t.first)].a)];
}

bool GrammarState::accepts(const std::string& bytes) const {
  if (bytes.empty()) return true;
  if (!next_[static_cast<unsigned char>(bytes[0])]) return false;
  Place p;
  p.threads = now_;
  return run(bytes, &p);
}

bool GrammarState::advance(const std::string& bytes) {
  Place p;
  p.threads = now_;
  p.complete = complete_;
  const bool ok = run(bytes, &p);
  set(ok ? std::move(p) : Place());
  return ok;
}

void JsonConstraint::took(int32_t id) {
  if (!is_end_(id)) state_.advance(text_(id));
}

bool JsonConstraint::allowed(int32_t id) const {
  if (is_end_(id)) return state_.complete() || !state_.can_go_on();
  const std::string t = text_(id);
  return !t.empty() && state_.accepts(t);
}

}  // namespace tikau
