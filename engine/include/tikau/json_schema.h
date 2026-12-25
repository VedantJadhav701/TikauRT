// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Answers in a given JSON form: while the model writes, only tokens are allowed that can still lead to a text that fits the
// schema. Small models follow a description of a format only most of the time; this makes it always (unless the answer is cut
// off by its length limit).
//
// Supported: type (object, array, string, integer, number, boolean, null, or a list of these), properties, required, items,
// minItems, maxItems, minimum, maximum, exclusiveMinimum and exclusiveMaximum (of integers), minLength, maxLength, enum, const, anyOf / oneOf, $ref to "#" or "#/$defs/...".
// Objects are written with their properties in the order of the schema and no others. Other keywords are an error rather than
// ignored, except for descriptions (title, description, default, examples, $schema, $id, format, additionalProperties: false).
// pattern: a regular expression for the whole string, "^...$", with . [ ] ( ) | * + ? {m,n} \\d \\w \\s.
// An empty schema ({}) or `true` means any JSON, {"type": "object"} alone any object. Strings are written without \u escapes.
//
// What may follow depends only on the text of the answer, so nothing has to be saved for a resumed run: it is replayed.
#include <bitset>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tikau/sampler.h"

namespace tikau {

// A pattern over bytes that may call itself (JSON in JSON).
class Grammar {
 public:
  static std::shared_ptr<const Grammar> from_json_schema(const std::string& schema, std::string* err);

 private:
  friend class GrammarState;
  friend struct SchemaCompiler;
  enum class Op : uint8_t { Byte, Split, Jump, Call, Return, End };
  struct Ins {
    Op op;
    int a, b;  // Byte: index into sets_. Split: both ways. Jump, Call: where to
  };
  std::vector<Ins> code_;
  std::vector<std::bitset<256>> sets_;
  int start_ = 0;
};

// How far a text has got in a grammar.
class GrammarState {
 public:
  explicit GrammarState(std::shared_ptr<const Grammar> g);
  void reset();
  bool accepts(const std::string& bytes) const;  // could the text go on with these?
  bool advance(const std::string& bytes);        // false (and dead from then on) if not
  bool complete() const { return complete_; }    // the text so far fits
  bool can_go_on() const { return !now_.empty(); }

 private:
  using Thread = std::pair<int, int>;  // next instruction (always a Byte), stack of calls
  struct Place {
    std::vector<Thread> threads;
    bool complete = false;
  };
  void follow(int pc, int stack, Place* to) const;
  bool run(const std::string& bytes, Place* p) const;
  void set(Place p);

  std::shared_ptr<const Grammar> g_;
  mutable std::vector<std::pair<int, int>> stacks_;           // return address, stack below; 0 is the empty one
  mutable std::map<std::pair<int, int>, int> stack_ids_;
  std::vector<Thread> now_;
  std::bitset<256> next_;  // first bytes that can follow
  bool complete_ = false;
};

// The same for tokens, for LookupGenerator.
class JsonConstraint : public TokenConstraint {
 public:
  // text: a token's bytes, "" for a control token.
  JsonConstraint(std::shared_ptr<const Grammar> g, std::function<std::string(int32_t)> text, std::function<bool(int32_t)> is_end)
      : state_(std::move(g)), text_(std::move(text)), is_end_(std::move(is_end)) {}
  void reset() override { state_.reset(); }
  void took(int32_t id) override;
  bool allowed(int32_t id) const override;
  bool complete() const { return state_.complete(); }

 private:
  GrammarState state_;
  std::function<std::string(int32_t)> text_;
  std::function<bool(int32_t)> is_end_;
};

}  // namespace tikau
