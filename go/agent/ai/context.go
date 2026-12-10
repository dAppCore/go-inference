// SPDX-License-Identifier: EUPL-1.2

// RAG disabled (2026-11-18): go-rag is retired and temporal Markov graphs replace
// it. Kept for reference. Delete this constraint to re-enable.
//go:build ignore

package ai

import (
	"context"
	"slices"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

// RAGContextAssembler adapts the package RAG helper to provider context
// injection.
type RAGContextAssembler struct {
	Task  TaskInfo
	Query func(TaskInfo) core.Result
}

// AssembleContext returns formatted retrieval context for the current chat.
func (a RAGContextAssembler) AssembleContext(_ context.Context, messages []inference.Message) core.Result {
	task := a.Task
	if core.Trim(task.Title) == "" && core.Trim(task.Description) == "" {
		task.Title = lastUserMessage(messages)
	}
	if core.Trim(task.Title) == "" && core.Trim(task.Description) == "" {
		return core.Ok("")
	}
	query := a.Query
	if query == nil {
		query = QueryRAGForTask
	}
	result := query(task)
	if !result.OK {
		return result
	}
	contextText, _ := result.Value.(string)
	return core.Ok(contextText)
}

func lastUserMessage(messages []inference.Message) string {
	for _, message := range slices.Backward(messages) {
		if core.Lower(core.Trim(message.Role)) == "user" {
			return core.Trim(message.Content)
		}
	}
	return ""
}
