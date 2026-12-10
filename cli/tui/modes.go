// SPDX-Licence-Identifier: EUPL-1.2

package tui

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

// The Modes tab: sampling presets applied to every turn. "Balanced" leaves the
// checkpoint's own declared sampling defaults in charge (the declares-
// discipline default); the others pin explicit values.

type mode struct {
	name string
	hint string
	opts func() []inference.GenerateOption
}

var modes = []mode{
	{"Balanced", "the checkpoint's declared sampling defaults — no overrides", func() []inference.GenerateOption { return nil }},
	{"Greedy", "temperature 0 — deterministic, benchmark-comparable", func() []inference.GenerateOption {
		return []inference.GenerateOption{inference.WithTemperature(0)}
	}},
	{"Creative", "temperature 1.2, top-p 0.95 — wander", func() []inference.GenerateOption {
		return []inference.GenerateOption{inference.WithTemperature(1.2), inference.WithTopP(0.95)}
	}},
	{"Coder", "temperature 0.2, thinking off — terse and literal", func() []inference.GenerateOption {
		off := false
		return []inference.GenerateOption{inference.WithTemperature(0.2), inference.WithEnableThinking(&off)}
	}},
}

type modeState struct{ selected int }

func (m modeState) current() mode { return modes[m.selected] }

func (m modeState) move(delta int) modeState {
	n := len(modes)
	m.selected = ((m.selected+delta)%n + n) % n
	return m
}

func (m modeState) view(width int, styles uiStyles) string {
	var b core.Builder
	b.WriteString(styles.title.Render("modes") + "\n\n")
	for i, md := range modes {
		cursor, name := "  ", styles.answer.Render(md.name)
		if i == m.selected {
			cursor, name = styles.accent.Render("› "), styles.accent.Render(md.name)
		}
		b.WriteString(cursor + name + "\n    " + styles.thought.Render(md.hint) + "\n\n")
	}
	b.WriteString(styles.status.Render("↑/↓ select — applies to every following turn"))
	return b.String()
}
