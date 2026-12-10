package classify

import (
	"bufio"
	"context"
	"io"
	"time"

	"github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
	golog "github.com/dappcore/go-log/go"
)

// ClassifyStats reports metrics from a ClassifyCorpus run.
type ClassifyStats struct {
	Total         int
	Skipped       int            // malformed or missing prompt field
	ByDomain      map[string]int // domain_1b label -> count
	Duration      time.Duration
	PromptsPerSec float64
}

// ClassifyOption configures ClassifyCorpus behaviour.
type ClassifyOption func(*classifyConfig)

type classifyConfig struct {
	batchSize      int
	promptField    string
	promptTemplate string
}

func defaultClassifyConfig() classifyConfig {
	return classifyConfig{
		batchSize:      8,
		promptField:    "prompt",
		promptTemplate: "Classify this text into exactly one category: technical, creative, ethical, casual.\n\nText: %s\n\nCategory:",
	}
}

// WithBatchSize sets the number of prompts per Classify call. Default 8.
func WithBatchSize(n int) ClassifyOption {
	return func(c *classifyConfig) { c.batchSize = n }
}

// WithPromptField sets which JSONL field contains the text to classify. Default "prompt".
func WithPromptField(field string) ClassifyOption {
	return func(c *classifyConfig) { c.promptField = field }
}

// WithPromptTemplate sets the classification prompt. Use %s for the text placeholder.
func WithPromptTemplate(tmpl string) ClassifyOption {
	return func(c *classifyConfig) { c.promptTemplate = tmpl }
}

// mapTokenToDomain maps a model output token to a 4-way domain label.
// Prefix matching exists because BPE tokenisation can fragment words into
// partial tokens (e.g. "cas" from "casual", "cre" from "creative"). We
// only match the known short fragments that actually appear in BPE output,
// NOT arbitrary prefixes like "cas" which would collide with "castle" etc.
func mapTokenToDomain(token string) string {
	if len(token) == 0 {
		return "unknown"
	}
	lower := core.Lower(token)
	switch {
	case lower == "technical" || lower == "tech":
		return "technical"
	case lower == "creative" || lower == "cre":
		return "creative"
	case lower == "ethical" || lower == "eth":
		return "ethical"
	case lower == "casual" || lower == "cas":
		return "casual"
	default:
		return "unknown"
	}
}

// ClassifyCorpus reads JSONL from input, batch-classifies each entry through
// model, and writes JSONL with domain_1b field added to output.
func ClassifyCorpus(ctx context.Context, model inference.TextModel,
	input io.Reader, output io.Writer, opts ...ClassifyOption) (*ClassifyStats, error) {

	cfg := defaultClassifyConfig()
	for _, o := range opts {
		o(&cfg)
	}

	stats := &ClassifyStats{ByDomain: make(map[string]int)}
	start := time.Now()

	scanner := bufio.NewScanner(input)
	// Start with a 64 KiB buffer and let the scanner grow on demand up to the
	// 1 MiB max, rather than committing the full megabyte per call — typical
	// JSONL records are far smaller, so the eager allocation is wasted bytes.
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	type pending struct {
		record map[string]any
		prompt string
	}

	// Presize to batchSize so the per-line appends never grow the slice
	// (it is reset to [:0] after each flush, never exceeding batchSize).
	// max(...,0) guards the degenerate non-positive batchSize configs.
	batch := make([]pending, 0, max(cfg.batchSize, 0))

	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		prompts := make([]string, len(batch))
		for i, p := range batch {
			prompts[i] = core.Sprintf(cfg.promptTemplate, p.prompt)
		}
		cr := model.Classify(ctx, prompts, inference.WithMaxTokens(1))
		if !cr.OK {
			return golog.E("ClassifyCorpus", "classify batch", core.NewError(cr.Error()))
		}
		results := cr.Value.([]inference.ClassifyResult)
		if len(results) != len(batch) {
			return golog.E(
				"ClassifyCorpus",
				core.Sprintf("classify batch returned %d results for %d prompts", len(results), len(batch)),
				nil,
			)
		}
		for i, r := range results {
			domain := mapTokenToDomain(r.Token.Text)
			batch[i].record["domain_1b"] = domain
			stats.ByDomain[domain]++
			stats.Total++

			mr := core.JSONMarshal(batch[i].record)
			if !mr.OK {
				return golog.E("ClassifyCorpus", "marshal output", mr.Value.(error))
			}
			line := mr.Bytes()
			// Write the marshalled bytes plus a newline directly: core.Print
			// would route through fmt (a format+"\n" concat and a []byte→any box
			// every record). AsString is zero-copy and safe — line is freshly
			// marshalled and not referenced again.
			core.WriteString(output, core.AsString(line))
			core.WriteString(output, "\n")
		}
		batch = batch[:0]
		return nil
	}

	for scanner.Scan() {
		var record map[string]any
		if r := core.JSONUnmarshal(scanner.Bytes(), &record); !r.OK {
			stats.Skipped++
			continue
		}
		promptVal, ok := record[cfg.promptField]
		if !ok {
			stats.Skipped++
			continue
		}
		prompt, ok := promptVal.(string)
		if !ok || prompt == "" {
			stats.Skipped++
			continue
		}

		batch = append(batch, pending{record: record, prompt: prompt})
		if len(batch) >= cfg.batchSize {
			if err := flush(); err != nil {
				return stats, err
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return stats, golog.E("ClassifyCorpus", "read input", err)
	}
	if err := flush(); err != nil {
		return stats, err
	}

	stats.Duration = time.Since(start)
	if stats.Duration > 0 {
		stats.PromptsPerSec = float64(stats.Total) / stats.Duration.Seconds()
	}

	return stats, nil
}
