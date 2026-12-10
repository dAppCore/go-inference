// SPDX-Licence-Identifier: EUPL-1.2

// Hand-rolled JSON-decoding for the OpenAI wire types. Fires at
// HTTP request-entry per chat-completion / responses / services
// call — the encoding/json reflect path costs 22-65 allocs on the
// canonical 1/5/20-turn chat shapes.
//
// The single-pass walker per type lands at ~7-13 allocs for typical
// shapes — predominantly the per-string clones the wire contract
// already requires. Pointer fields (Temperature/TopP/MinP/TopK/MaxTokens)
// take address of stack-allocated locals only when the field is
// present and not null.
//
// All decoders SkipJSONValue past unknown fields (matches the
// stdlib default — DisallowUnknownFields is not configured on the
// adapter).

package openai

import (
	core "github.com/dappcore/go"

	"github.com/dappcore/go-inference/go/jsonenc"
)

// UnmarshalJSON walks the ChatCompletionRequest wire shape in a
// single pass. Replaces the encoding/json reflect path; saves the
// per-field reflect.Value boxing and the per-pointer-field heap
// escape.
func (r *ChatCompletionRequest) UnmarshalJSON(data []byte) error {
	*r = ChatCompletionRequest{}
	i, err := jsonenc.MatchObjectStart(data, 0)
	if err != nil {
		return err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		i, err = r.unmarshalField(data, i, key)
		if err != nil {
			return err
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return nil
		}
		return jsonenc.ErrInvalidJSON
	}
}

// unmarshalField dispatches one ChatCompletionRequest field by key.
func (r *ChatCompletionRequest) unmarshalField(data []byte, i int, key []byte) (int, error) {
	switch string(key) {
	case "model":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.Model = s
		return next, nil
	case "messages":
		msgs, next, err := parseChatMessageArray(data, i)
		if err != nil {
			return next, err
		}
		r.Messages = msgs
		return next, nil
	case "tools":
		// Tools carry a nested schema and only appear on agentic requests (off
		// the hot chat path), so capture the span and reflect-decode just this
		// field rather than hand-rolling the tree — the fast path still owns
		// model / messages / sampling.
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		next, err := jsonenc.SkipJSONValue(data, i)
		if err != nil {
			return next, err
		}
		if res := core.JSONUnmarshal(data[i:next], &r.Tools); !res.OK {
			return next, res.Err()
		}
		return next, nil
	case "tool_choice":
		// tool_choice carries a variant string-or-object shape (ToolChoice's own
		// UnmarshalJSON, jsondec.go) and — like tools — only appears on agentic
		// requests, so it reflect-decodes the captured span rather than
		// hand-rolling the branch here.
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		next, err := jsonenc.SkipJSONValue(data, i)
		if err != nil {
			return next, err
		}
		var choice ToolChoice
		if res := core.JSONUnmarshal(data[i:next], &choice); !res.OK {
			return next, res.Err()
		}
		r.ToolChoice = &choice
		return next, nil
	case "response_format":
		// response_format nests an arbitrary JSON-schema document and only
		// appears on structured-output requests — same cold-path rationale as
		// tools / tool_choice above.
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		next, err := jsonenc.SkipJSONValue(data, i)
		if err != nil {
			return next, err
		}
		var format ResponseFormat
		if res := core.JSONUnmarshal(data[i:next], &format); !res.OK {
			return next, res.Err()
		}
		r.ResponseFormat = &format
		return next, nil
	case "temperature":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.Temperature = &v
		return next, nil
	case "top_p":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.TopP = &v
		return next, nil
	case "min_p":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.MinP = &v
		return next, nil
	case "top_k":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONInt(data, i)
		if err != nil {
			return next, err
		}
		k := int(v)
		r.TopK = &k
		return next, nil
	case "max_tokens":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONInt(data, i)
		if err != nil {
			return next, err
		}
		k := int(v)
		r.MaxTokens = &k
		return next, nil
	case "reasoning_effort":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.ReasoningEffort = s
		return next, nil
	case "chat_template_kwargs":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		kw, next, err := parseChatTemplateKwargs(data, i)
		if err != nil {
			return next, err
		}
		r.ChatTemplateKwargs = kw
		return next, nil
	case "mm_processor_kwargs":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		kw, next, err := parseMMProcessorKwargs(data, i)
		if err != nil {
			return next, err
		}
		r.MMProcessorKwargs = kw
		return next, nil
	case "stream":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONBool(data, i)
		if err != nil {
			return next, err
		}
		r.Stream = v
		return next, nil
	case "stop":
		next, err := jsonenc.SkipJSONValue(data, i)
		if err != nil {
			return next, err
		}
		stops, err := jsonenc.ParseJSONStringList(data[i:next])
		if err != nil {
			return next, err
		}
		r.Stop = stops
		return next, nil
	case "user":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.User = s
		return next, nil
	}
	return jsonenc.SkipJSONValue(data, i)
}

// parseChatMessageArray walks a JSON array of ChatMessage objects.
func parseChatMessageArray(data []byte, i int) ([]ChatMessage, int, error) {
	if jsonenc.IsJSONNull(data, i) {
		return nil, i + 4, nil
	}
	i, err := jsonenc.MatchArrayStart(data, i)
	if err != nil {
		return nil, i, err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == ']' {
		return nil, i + 1, nil
	}
	// Pre-size from an exact element count (alloc-free scan) so the
	// per-message append never re-grows. Twenty-turn requests previously
	// paid the geometric 1,2,4,8,16,32 backing-array cascade here.
	out := make([]ChatMessage, 0, jsonenc.CountJSONArrayElements(data, i))
	for {
		msg, next, err := parseChatMessage(data, i)
		if err != nil {
			return nil, next, err
		}
		out = append(out, msg)
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i = jsonenc.SkipJSONWhitespace(data, i+1)
			continue
		}
		if data[i] == ']' {
			return out, i + 1, nil
		}
		return nil, i, jsonenc.ErrInvalidJSON
	}
}

// parseChatMessage walks a single ChatMessage object at data[i].
func parseChatMessage(data []byte, i int) (ChatMessage, int, error) {
	var msg ChatMessage
	i, err := jsonenc.MatchObjectStart(data, i)
	if err != nil {
		return msg, i, err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return msg, i + 1, nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return msg, next, err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		switch string(key) {
		case "role":
			s, vnext, verr := jsonenc.ParseJSONString(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			msg.Role = s
			i = vnext
		case "content":
			// Plain string stays on the zero-alloc fast path; a part
			// array (multimodal content, #98) is the cold path — it
			// carries base64 images, so the stdlib decode in
			// applyContentParts is noise against the payload itself.
			if i < len(data) && data[i] == '[' {
				vnext, verr := jsonenc.SkipJSONValue(data, i)
				if verr != nil {
					return msg, vnext, verr
				}
				var parts []chatContentPart
				if result := core.JSONUnmarshal(data[i:vnext], &parts); !result.OK {
					return msg, vnext, result.Err()
				}
				if perr := msg.applyContentParts(parts); perr != nil {
					return msg, vnext, perr
				}
				i = vnext
				break
			}
			if jsonenc.IsJSONNull(data, i) {
				i += 4
				break
			}
			s, vnext, verr := jsonenc.ParseJSONString(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			msg.Content = s
			i = vnext
		case "reasoning", "reasoning_content":
			if jsonenc.IsJSONNull(data, i) {
				i += 4
				break
			}
			s, vnext, verr := jsonenc.ParseJSONString(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			if string(key) == "reasoning" {
				msg.Reasoning = s
			} else {
				msg.ReasoningContent = s
			}
			i = vnext
		case "tool_calls":
			// Assistant history replayed by a stateless client: decode the
			// call list so openAIMessageContent can re-render each call into
			// its native span. Cold path — stdlib decode over the subslice,
			// like the content-part array above.
			if jsonenc.IsJSONNull(data, i) {
				i += 4
				break
			}
			vnext, verr := jsonenc.SkipJSONValue(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			var calls []ToolCall
			if result := core.JSONUnmarshal(data[i:vnext], &calls); !result.OK {
				return msg, vnext, result.Err()
			}
			msg.ToolCalls = calls
			i = vnext
		default:
			vnext, verr := jsonenc.SkipJSONValue(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			i = vnext
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return msg, i + 1, nil
		}
		return msg, i, jsonenc.ErrInvalidJSON
	}
}

// UnmarshalJSON walks the ResponseRequest wire shape in a single pass.
// Same dispatch shape as ChatCompletionRequest with the Responses
// field-name set (input / instructions / max_output_tokens).
func (r *ResponseRequest) UnmarshalJSON(data []byte) error {
	*r = ResponseRequest{}
	i, err := jsonenc.MatchObjectStart(data, 0)
	if err != nil {
		return err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		i, err = r.unmarshalField(data, i, key)
		if err != nil {
			return err
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return nil
		}
		return jsonenc.ErrInvalidJSON
	}
}

// parseChatTemplateKwargs walks a chat_template_kwargs object, capturing the
// fields the runtime acts on (enable_thinking) and skipping the rest — mirrors
// the single-pass object walk in UnmarshalJSON.
func parseChatTemplateKwargs(data []byte, i int) (*ChatTemplateKwargs, int, error) {
	i, err := jsonenc.MatchObjectStart(data, i)
	if err != nil {
		return nil, i, err
	}
	kw := &ChatTemplateKwargs{}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return kw, i + 1, nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return nil, next, err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		switch string(key) {
		case "enable_thinking":
			if jsonenc.IsJSONNull(data, i) {
				i += 4
			} else {
				v, n, err := jsonenc.ParseJSONBool(data, i)
				if err != nil {
					return nil, n, err
				}
				kw.EnableThinking = &v
				i = n
			}
		case "thinking_budget":
			if jsonenc.IsJSONNull(data, i) {
				i += 4
			} else {
				v, n, err := jsonenc.ParseJSONInt(data, i)
				if err != nil {
					return nil, n, err
				}
				budget := int(v)
				kw.ThinkingBudget = &budget
				i = n
			}
		case "preserve_thinking":
			if jsonenc.IsJSONNull(data, i) {
				i += 4
			} else {
				v, n, err := jsonenc.ParseJSONBool(data, i)
				if err != nil {
					return nil, n, err
				}
				kw.PreserveThinking = &v
				i = n
			}
		default:
			n, err := jsonenc.SkipJSONValue(data, i)
			if err != nil {
				return nil, n, err
			}
			i = n
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return kw, i + 1, nil
		}
		return nil, i, jsonenc.ErrInvalidJSON
	}
}

// parseMMProcessorKwargs walks an mm_processor_kwargs object, capturing the
// fields the runtime acts on (max_soft_tokens) and skipping the rest — mirrors
// the single-pass object walk in parseChatTemplateKwargs.
func parseMMProcessorKwargs(data []byte, i int) (*MMProcessorKwargs, int, error) {
	i, err := jsonenc.MatchObjectStart(data, i)
	if err != nil {
		return nil, i, err
	}
	kw := &MMProcessorKwargs{}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return kw, i + 1, nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return nil, next, err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		switch string(key) {
		case "max_soft_tokens":
			if jsonenc.IsJSONNull(data, i) {
				i += 4
			} else {
				v, n, err := jsonenc.ParseJSONInt(data, i)
				if err != nil {
					return nil, n, err
				}
				budget := int(v)
				kw.MaxSoftTokens = &budget
				i = n
			}
		default:
			n, err := jsonenc.SkipJSONValue(data, i)
			if err != nil {
				return nil, n, err
			}
			i = n
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return kw, i + 1, nil
		}
		return nil, i, jsonenc.ErrInvalidJSON
	}
}

func (r *ResponseRequest) unmarshalField(data []byte, i int, key []byte) (int, error) {
	switch string(key) {
	case "model":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.Model = s
		return next, nil
	case "input":
		msgs, next, err := parseResponseInputMessageArray(data, i)
		if err != nil {
			return next, err
		}
		r.Input = msgs
		return next, nil
	case "instructions":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.Instructions = s
		return next, nil
	case "temperature":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.Temperature = &v
		return next, nil
	case "top_p":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.TopP = &v
		return next, nil
	case "min_p":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONFloat32(data, i)
		if err != nil {
			return next, err
		}
		r.MinP = &v
		return next, nil
	case "top_k":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONInt(data, i)
		if err != nil {
			return next, err
		}
		k := int(v)
		r.TopK = &k
		return next, nil
	case "max_output_tokens":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONInt(data, i)
		if err != nil {
			return next, err
		}
		k := int(v)
		r.MaxOutputTokens = &k
		return next, nil
	case "stream":
		if jsonenc.IsJSONNull(data, i) {
			return i + 4, nil
		}
		v, next, err := jsonenc.ParseJSONBool(data, i)
		if err != nil {
			return next, err
		}
		r.Stream = v
		return next, nil
	case "stop":
		next, err := jsonenc.SkipJSONValue(data, i)
		if err != nil {
			return next, err
		}
		stops, err := jsonenc.ParseJSONStringList(data[i:next])
		if err != nil {
			return next, err
		}
		r.Stop = stops
		return next, nil
	case "user":
		s, next, err := jsonenc.ParseJSONString(data, i)
		if err != nil {
			return next, err
		}
		r.User = s
		return next, nil
	}
	return jsonenc.SkipJSONValue(data, i)
}

// parseResponseInputMessageArray walks a JSON array of
// ResponseInputMessage objects.
func parseResponseInputMessageArray(data []byte, i int) ([]ResponseInputMessage, int, error) {
	if jsonenc.IsJSONNull(data, i) {
		return nil, i + 4, nil
	}
	i, err := jsonenc.MatchArrayStart(data, i)
	if err != nil {
		return nil, i, err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == ']' {
		return nil, i + 1, nil
	}
	// Pre-size from an exact element count (alloc-free scan) so the
	// per-message append never re-grows — same shape as
	// parseChatMessageArray.
	out := make([]ResponseInputMessage, 0, jsonenc.CountJSONArrayElements(data, i))
	for {
		msg, next, err := parseResponseInputMessage(data, i)
		if err != nil {
			return nil, next, err
		}
		out = append(out, msg)
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) {
			return nil, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i = jsonenc.SkipJSONWhitespace(data, i+1)
			continue
		}
		if data[i] == ']' {
			return out, i + 1, nil
		}
		return nil, i, jsonenc.ErrInvalidJSON
	}
}

// parseResponseInputMessage walks one ResponseInputMessage at data[i].
func parseResponseInputMessage(data []byte, i int) (ResponseInputMessage, int, error) {
	var msg ResponseInputMessage
	i, err := jsonenc.MatchObjectStart(data, i)
	if err != nil {
		return msg, i, err
	}
	i = jsonenc.SkipJSONWhitespace(data, i)
	if i < len(data) && data[i] == '}' {
		return msg, i + 1, nil
	}
	for {
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) || data[i] != '"' {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		key, next, err := jsonenc.ParseJSONStringRaw(data, i)
		if err != nil {
			return msg, next, err
		}
		i = jsonenc.SkipJSONWhitespace(data, next)
		if i >= len(data) || data[i] != ':' {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		i = jsonenc.SkipJSONWhitespace(data, i+1)
		switch string(key) {
		case "role":
			s, vnext, verr := jsonenc.ParseJSONString(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			msg.Role = s
			i = vnext
		case "content":
			s, vnext, verr := jsonenc.ParseJSONString(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			msg.Content = s
			i = vnext
		default:
			vnext, verr := jsonenc.SkipJSONValue(data, i)
			if verr != nil {
				return msg, vnext, verr
			}
			i = vnext
		}
		i = jsonenc.SkipJSONWhitespace(data, i)
		if i >= len(data) {
			return msg, i, jsonenc.ErrInvalidJSON
		}
		if data[i] == ',' {
			i++
			continue
		}
		if data[i] == '}' {
			return msg, i + 1, nil
		}
		return msg, i, jsonenc.ErrInvalidJSON
	}
}
