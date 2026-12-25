// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Chat memory: turn a conversation into the prompt of its next answer, so that the cache of the turns before is used again.
//
// The caller keeps the messages as text and passes all of them with every question. What the session still holds (its token
// ids) decides how much has to be read: normally only the new question.
//  - An answer is taken over with the tokens the model wrote. Encoding its text again can give other tokens for the same
//    text, and everything after the first difference would have to be read again.
//  - A conversation longer than the context loses its oldest turns, always whole ones, so that what the model sees is
//    still a well-formed chat. They are cut out of the cache (Session::drop), nothing is read again; the first token always
//    stays.
//  - Nothing held (another model, a damaged file): the prompt is complete in itself and is simply read.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tikau {

class Tokenizer;

// The text around the messages. Every part starts and ends at a control token or a newline next to one, so parts can be
// encoded one by one.
struct ChatFormat {
  std::string before_user, after_user, after_answer;
};

// The model's format, from the turn markers in its vocabulary (Llama 3, Gemma, ChatML). False: none known.
bool detect_chat_format(const Tokenizer& tok, ChatFormat* f);

struct ChatCodec {
  std::vector<int32_t> bos;  // what a prompt starts with; may be empty
  std::function<std::vector<int32_t>(const std::string&)> encode;  // without BOS, control tokens parsed
  std::function<std::string(int32_t)> decode;
};
ChatCodec chat_codec(const Tokenizer& tok);  // tok must outlive it

struct ChatTurn {
  std::string user, answer;  // the last turn's answer is not used: it is the one to be written
};

struct ChatPrompt {
  std::vector<int32_t> ids;
  int64_t first = 0;  // turns before this one are left out
  // ids go on from the held tokens once [cut_begin, cut_begin + cut_count) is removed from them.
  int64_t cut_begin = 0, cut_count = 0;
};

// held: the conversation the session holds (ResumableGenerator::held()), may be empty or about something else. The oldest
// turns are left out until the prompt has at most max_prompt tokens; the last question always stays. Turns left out once do
// not come back while the session holds the rest.
ChatPrompt make_chat_prompt(const ChatCodec& codec, const ChatFormat& f, const std::vector<ChatTurn>& turns,
                            const std::vector<int32_t>& held, int64_t max_prompt);

}  // namespace tikau
