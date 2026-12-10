// SPDX-License-Identifier: EUPL-1.2

package orchestrator

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/agent/work"
)

func ExampleCommit() {
	run := work.Run{ID: "run-1", Status: work.RunQueued}
	commit := Commit{Run: &run, CreateRun: true}
	core.Println(commit.CreateRun, commit.Run.Status)
	// Output: true queued
}
