// SPDX-License-Identifier: EUPL-1.2

package orchestrator

import (
	"context"
	"sync"
	"testing"
	"time"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/agent/queue"
	"github.com/dappcore/go-inference/go/agent/work"
	"github.com/dappcore/go-inference/go/agent/workspace"
	coreio "github.com/dappcore/go-io/go"
)

type acceptanceSequenceIDs struct {
	values []string
}

func (ids *acceptanceSequenceIDs) New() string {
	if len(ids.values) == 0 {
		return "acceptance-fallback-id"
	}
	value := ids.values[0]
	ids.values = ids.values[1:]
	return value
}

func orchestratorCompletedAcceptanceRun(t *testing.T, fixture *orchestratorFixture) (work.Project, work.Run) {
	t.Helper()
	_, project, _ := fixture.registerRepository()
	run := work.Run{ID: "review-run", WorkID: "work-1", ProjectID: project.ID, Provider: "fake", SourceRevision: project.SourceRevision, Number: 1, Attempt: 1, Status: work.RunCompleted, UpdatedAt: fixture.at}
	preparedResult := fixture.manager.PrepareRun(context.Background(), project, run)
	core.AssertTrue(t, preparedResult.OK, preparedResult.Error())
	prepared := preparedResult.Value.(workspace.RunWorkspace)
	core.AssertTrue(t, core.WriteFile(core.PathJoin(prepared.Path, "agent.txt"), []byte("agent\n"), 0o600).OK)
	captureResult := fixture.manager.CaptureRun(context.Background(), prepared)
	core.AssertTrue(t, captureResult.OK, captureResult.Error())
	capture := captureResult.Value.(workspace.Capture)
	core.AssertTrue(t, capture.Pushed, capture.Summary)
	run.Branch = prepared.Branch
	run.DurableRevision = capture.DurableRevision
	run.ExecutionRevision = capture.Revision
	run.Worktree = prepared.Path
	fixture.store.runs[run.ID] = run
	return project, run
}

func orchestratorAcceptanceSourceSnapshot(t *testing.T, source string) string {
	t.Helper()
	parts := []string{
		orchestratorRunGit(t, source, "symbolic-ref", "--short", "HEAD"),
		orchestratorRunGit(t, source, "rev-parse", "HEAD"),
		orchestratorRunGit(t, source, "status", "--porcelain=v1", "--untracked-files=all"),
		orchestratorRunGit(t, source, "diff", "--cached", "--binary"),
		orchestratorRunGit(t, source, "remote", "-v"),
		orchestratorRunGit(t, source, "for-each-ref", "--format=%(refname) %(objectname)"),
	}
	return core.Join("\n--snapshot--\n", parts...)
}

func orchestratorAcceptanceCount(store *orchestratorTestStore, status string) int {
	store.mu.Lock()
	defer store.mu.Unlock()
	count := 0
	for _, receipt := range store.acceptances {
		if receipt.Status == status {
			count++
		}
	}
	return count
}

func orchestratorSeedDurableReviewCleanup(t *testing.T, fixture *orchestratorFixture, run work.Run) (work.Event, workspace.RecoveryReceipt) {
	t.Helper()
	receipt := workspace.RecoveryReceipt{
		Kind: "review", ProjectID: run.ProjectID, WorkID: run.WorkID, RunID: run.ID,
		RunNumber: run.Number, ReviewID: "retained-review", Branch: "lem/integration/review-run/retained-review",
		Worktree: core.PathJoin(t.TempDir(), "retained review worktree"),
	}
	retained := work.Event{
		ID: "durable-review-cleanup-retained", RunID: run.ID, WorkID: run.WorkID,
		Kind: "review_cleanup_retained", Title: "provisional workspace cleanup retained",
		Detail: receipt.Worktree, DetailJSON: core.JSONMarshalString(receipt), CreatedAt: fixture.at,
	}
	committed := fixture.store.Commit(Commit{Event: &retained})
	core.AssertTrue(t, committed.OK, committed.Error())
	return retained, receipt
}

func TestAcceptOrchestratorReviewChangesGuardsDurableCleanupBeforeWorkspaceMutation(t *testing.T) {
	tests := []struct {
		name       string
		seedEvents func(*orchestratorFixture, work.Run, work.Event, workspace.RecoveryReceipt)
		wantOK     bool
		wantError  string
	}{
		{name: "unresolved exact receipt", wantError: "retained review cleanup recovery"},
		{
			name: "invalid durable receipt fails closed", wantError: "durable retained review cleanup recovery is invalid",
			seedEvents: func(fixture *orchestratorFixture, _ work.Run, retained work.Event, _ workspace.RecoveryReceipt) {
				fixture.store.mu.Lock()
				for index := range fixture.store.events {
					if fixture.store.events[index].ID == retained.ID {
						fixture.store.events[index].DetailJSON = "{"
					}
				}
				fixture.store.mu.Unlock()
			},
		},
		{
			name: "failed outcome remains unresolved", wantError: "retained review cleanup recovery",
			seedEvents: func(fixture *orchestratorFixture, run work.Run, retained work.Event, receipt workspace.RecoveryReceipt) {
				failed := work.Event{
					ID: "durable-review-cleanup-failed", RunID: run.ID, WorkID: run.WorkID,
					Kind: "cleanup_recovery_failed", Title: "cleanup recovery failed", Detail: receipt.Worktree,
					DetailJSON: core.JSONMarshalString(cleanupRecoveryOutcome{
						RecoveryEventID: retained.ID, Receipt: receipt, Error: "cleanup remains retained",
					}), CreatedAt: fixture.at.Add(time.Second),
				}
				core.AssertTrue(t, fixture.store.Commit(Commit{Event: &failed}).OK)
			},
		},
		{
			name: "malformed success fails closed", wantError: "success outcome contains a failure",
			seedEvents: func(fixture *orchestratorFixture, run work.Run, retained work.Event, receipt workspace.RecoveryReceipt) {
				succeeded := work.Event{
					ID: "durable-review-cleanup-malformed-success", RunID: run.ID, WorkID: run.WorkID,
					Kind: "cleanup_recovery_succeeded", Title: "cleanup recovery succeeded", Detail: receipt.Worktree,
					DetailJSON: core.JSONMarshalString(cleanupRecoveryOutcome{
						RecoveryEventID: retained.ID, Receipt: receipt, Error: "not actually clean",
					}), CreatedAt: fixture.at.Add(time.Second),
				}
				core.AssertTrue(t, fixture.store.Commit(Commit{Event: &succeeded}).OK)
			},
		},
		{
			name: "exact success resolves receipt", wantOK: true,
			seedEvents: func(fixture *orchestratorFixture, run work.Run, retained work.Event, receipt workspace.RecoveryReceipt) {
				succeeded := work.Event{
					ID: "durable-review-cleanup-success", RunID: run.ID, WorkID: run.WorkID,
					Kind: "cleanup_recovery_succeeded", Title: "cleanup recovery succeeded", Detail: receipt.Worktree,
					DetailJSON: core.JSONMarshalString(cleanupRecoveryOutcome{
						RecoveryEventID: retained.ID, Receipt: receipt,
					}), CreatedAt: fixture.at.Add(time.Second),
				}
				core.AssertTrue(t, fixture.store.Commit(Commit{Event: &succeeded}).OK)
			},
		},
		{
			name: "exact success folds duplicate aliases", wantOK: true,
			seedEvents: func(fixture *orchestratorFixture, run work.Run, retained work.Event, receipt workspace.RecoveryReceipt) {
				alias := retained
				alias.ID = "durable-review-cleanup-retained-alias"
				alias.CreatedAt = fixture.at.Add(time.Second)
				core.AssertTrue(t, fixture.store.Commit(Commit{Event: &alias}).OK)
				succeeded := work.Event{
					ID: "durable-review-cleanup-alias-success", RunID: run.ID, WorkID: run.WorkID,
					Kind: "cleanup_recovery_succeeded", Title: "cleanup recovery succeeded", Detail: receipt.Worktree,
					DetailJSON: core.JSONMarshalString(cleanupRecoveryOutcome{
						RecoveryEventID: retained.ID, Receipt: receipt,
					}), CreatedAt: fixture.at.Add(2 * time.Second),
				}
				core.AssertTrue(t, fixture.store.Commit(Commit{Event: &succeeded}).OK)
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			fixture := newOrchestratorFixture(t)
			_, run := orchestratorCompletedAcceptanceRun(t, fixture)
			retained, receipt := orchestratorSeedDurableReviewCleanup(t, fixture, run)
			if test.seedEvents != nil {
				test.seedEvents(fixture, run, retained, receipt)
			}
			fixture.ids.mu.Lock()
			idCountBefore := fixture.ids.number
			fixture.ids.mu.Unlock()
			result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
			core.AssertEqual(t, test.wantOK, result.OK)
			if !test.wantOK {
				core.AssertContains(t, result.Error(), test.wantError)
				assertNamesWorktree(t, result.Error(), receipt.Worktree)
				fixture.ids.mu.Lock()
				idCountAfter := fixture.ids.number
				fixture.ids.mu.Unlock()
				core.AssertEqual(t, idCountBefore, idCountAfter)
			}
		})
	}
}

func TestAccept_Orchestrator_ReviewChanges_Good(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertTrue(t, result.OK, result.Error())
	review := result.Value.(workspace.ChangeReview)
	core.AssertEqual(t, run.ID, review.RunID)
	core.AssertEqual(t, run.DurableRevision, review.AgentTip)
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "prepared"))
	last := fixture.store.commits[len(fixture.store.commits)-1]
	core.AssertTrue(t, last.Run == nil && last.Event != nil && last.Acceptance != nil)
	core.AssertEqual(t, "changes_reviewed", last.Event.Kind)
	core.AssertEqual(t, "prepared", last.Acceptance.Status)
	durable := decodeChangeReview(last.Acceptance.ValidationJSON)
	core.AssertTrue(t, durable.OK, durable.Error())
	core.AssertEqual(t, review, durable.Value.(workspace.ChangeReview))
}

func TestAccept_Orchestrator_ReviewChanges_Bad(t *testing.T) {
	var orchestrator *Orchestrator
	core.AssertFalse(t, orchestrator.ReviewChanges(context.Background(), "run").OK)
	fixture := newOrchestratorFixture(t)
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), "missing").OK)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	fixture.store.overrideRun("not a run")
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.store.clearRunOverride()
	stored := fixture.store.runs[run.ID]
	stored.Status = work.RunFailed
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.store.runs[run.ID] = run
	stored = fixture.store.runs[run.ID]
	stored.ProjectID = "missing-project"
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.store.runs[run.ID] = run
	fixture.store.overrideProjectID("not a project")
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.store.clearProjectIDOverride()
	dirtyPath := core.PathJoin(project.RepositoryRoot, "unreviewed.txt")
	core.AssertTrue(t, core.WriteFile(dirtyPath, []byte("dirty\n"), 0o600).OK)
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	core.AssertTrue(t, core.Remove(dirtyPath).OK)
	fixture.clock.Set(time.Time{})
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.clock.Set(fixture.at)
	originalIDs := fixture.orchestrator.ids
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{""}}
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{"receipt-id", ""}}
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.orchestrator.ids = originalIDs
	fixture.store.failNext(func(commit Commit) bool { return commit.Acceptance != nil })
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
}

func TestAccept_latestPreparedReview_Bad(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	fixture.store.mu.Lock()
	fixture.store.acceptances = append(fixture.store.acceptances, work.Acceptance{
		ID: "other-review", RunID: "other-run", Status: "prepared", UpdatedAt: fixture.at,
	})
	fixture.store.mu.Unlock()
	result := fixture.orchestrator.latestPreparedReview("requested-run")
	core.AssertFalse(t, result.OK)
	core.AssertContains(t, result.Error(), "no durable prepared review")
}

func TestAcceptOrchestratorReviewCommitFailureAbandonsProvisionalIntegration(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	var review workspace.ChangeReview
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance == nil {
			return
		}
		decoded := decodeChangeReview(commit.Acceptance.ValidationJSON)
		core.AssertTrue(t, decoded.OK, decoded.Error())
		review = decoded.Value.(workspace.ChangeReview)
	}
	fixture.store.failNext(func(commit Commit) bool { return commit.Acceptance != nil })

	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, result.OK)
	core.AssertNotEqual(t, "", review.IntegrationPath)
	workspaceRoot := core.PathDir(core.PathDir(project.ClonePath))
	core.AssertFalse(t, core.Stat(review.IntegrationPath).OK)
	core.AssertEqual(t, "", orchestratorRunGit(t, workspaceRoot, "--git-dir", project.ClonePath, "branch", "--list", review.IntegrationBranch))
}

func TestAcceptOrchestratorOuterDeferredCleanupPersistsExactRecovery(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	cleanupShouldFail := false
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed" {
			cleanupShouldFail = true
		}
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed"
	})
	fixture.git.setFailure(func(command workspace.Command) bool {
		return cleanupShouldFail && orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
			(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})

	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, result.OK)
	recoveryResult := fixture.manager.Recovery(run.ID)
	core.AssertTrue(t, recoveryResult.OK, recoveryResult.Error())
	recoveries := recoveryResult.Value.([]workspace.RecoveryReceipt)
	core.AssertEqual(t, 1, len(recoveries))
	if len(recoveries) == 0 {
		return
	}
	receiptJSON := core.JSONMarshalString(recoveries[0])
	core.AssertContains(t, result.Error(), receiptJSON)
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			core.AssertEqual(t, recoveries[0].Worktree, event.Detail)
			core.AssertEqual(t, receiptJSON, event.DetailJSON)
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAccept_Orchestrator_ReviewChanges_Ugly(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(nil, "run").OK)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(cancelled, "run").OK)
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), " ").OK)
	core.AssertTrue(t, fixture.orchestrator.Close().OK)
	core.AssertFalse(t, fixture.orchestrator.ReviewChanges(context.Background(), "run").OK)
}

func TestAcceptOrchestratorReviewChangesPersistsConflictForLatestReject(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	core.AssertTrue(t, core.WriteFile(core.PathJoin(run.Worktree, "README.md"), []byte("agent conflict\n"), 0o600).OK)
	captureResult := fixture.manager.CaptureRun(context.Background(), workspace.RunWorkspace{
		Project: project, RunID: run.ID, Path: run.Worktree, Branch: run.Branch, BaseRevision: run.SourceRevision,
		DurableRevision: run.DurableRevision,
	})
	core.AssertTrue(t, captureResult.OK, captureResult.Error())
	capture := captureResult.Value.(workspace.Capture)
	run.DurableRevision = capture.DurableRevision
	run.ExecutionRevision = capture.Revision
	fixture.store.runs[run.ID] = run
	core.AssertTrue(t, core.WriteFile(core.PathJoin(project.RepositoryRoot, "README.md"), []byte("source conflict\n"), 0o600).OK)
	orchestratorRunGit(t, project.RepositoryRoot, "add", "README.md")
	orchestratorRunGit(t, project.RepositoryRoot, "commit", "-m", "source conflict")

	reviewResult := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertTrue(t, reviewResult.OK, reviewResult.Error())
	review := reviewResult.Value.(workspace.ChangeReview)
	core.AssertTrue(t, len(review.Conflicts) > 0)
	canonical := core.JSONMarshalString(review)
	last := fixture.store.commits[len(fixture.store.commits)-1]
	core.AssertTrue(t, last.Run == nil && last.Acceptance != nil && last.Event != nil)
	core.AssertEqual(t, "conflicted", last.Acceptance.Status)
	core.AssertEqual(t, canonical, last.Acceptance.ValidationJSON)
	core.AssertEqual(t, "changes_reviewed", last.Event.Kind)
	core.AssertEqual(t, canonical, last.Event.DetailJSON)
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	rejected := fixture.orchestrator.Reject(context.Background(), run.ID)
	core.AssertTrue(t, rejected.OK, rejected.Error())
	core.AssertEqual(t, canonical, rejected.Value.(work.Acceptance).ValidationJSON)
}

func TestAcceptOrchestratorReviewChangesPersistsValidationFailureForLatestReject(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	queueResult := queue.NewController(queue.Policy{
		Version: 1, Dispatch: queue.DispatchConfig{DefaultAgent: "fake", GlobalConcurrency: 1, TimeoutMinutes: 60,
			Validation: []queue.Command{{Command: "git", Args: []string{"rev-parse", "--verify", "refs/heads/missing"}}}},
		Concurrency: map[string]queue.ConcurrencyLimit{"fake": {Total: 1}}, Rates: map[string]queue.RateConfig{}, Providers: map[string]queue.NativeConfig{},
	}, fixture.store.queue, nil)
	core.AssertTrue(t, queueResult.OK, queueResult.Error())
	fixture.orchestrator.queue = queueResult.Value.(*queue.Controller)
	firstResult := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertTrue(t, firstResult.OK, firstResult.Error())
	firstJSON := core.JSONMarshalString(firstResult.Value.(workspace.ChangeReview))
	secondResult := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertTrue(t, secondResult.OK, secondResult.Error())
	second := secondResult.Value.(workspace.ChangeReview)
	core.AssertFalse(t, second.Validation[0].Passed)
	canonical := core.JSONMarshalString(second)
	core.AssertTrue(t, canonical != firstJSON)
	last := fixture.store.commits[len(fixture.store.commits)-1]
	core.AssertTrue(t, last.Run == nil && last.Acceptance != nil && last.Event != nil)
	core.AssertEqual(t, "validation_failed", last.Acceptance.Status)
	core.AssertEqual(t, canonical, last.Acceptance.ValidationJSON)
	core.AssertEqual(t, "changes_reviewed", last.Event.Kind)
	core.AssertEqual(t, canonical, last.Event.DetailJSON)
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	rejected := fixture.orchestrator.Reject(context.Background(), run.ID)
	core.AssertTrue(t, rejected.OK, rejected.Error())
	core.AssertEqual(t, canonical, rejected.Value.(work.Acceptance).ValidationJSON)
}

func TestAccept_Orchestrator_Accept_Good(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertTrue(t, result.OK, result.Error())
	receipt := result.Value.(work.Acceptance)
	core.AssertEqual(t, "accepted", receipt.Status)
	core.AssertEqual(t, work.RunAccepted, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "accepted"))
	last := fixture.store.commits[len(fixture.store.commits)-1]
	core.AssertTrue(t, last.Run != nil && last.Event != nil && last.Acceptance != nil)
	repeated := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertTrue(t, repeated.OK, repeated.Error())
	core.AssertEqual(t, receipt, repeated.Value.(work.Acceptance))
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "accepted"))
}

func TestAccept_Orchestrator_Accept_Bad(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review}).OK)
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	fixture.store.overrideRun("not a run")
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.clearRunOverride()
	wrongWork := review
	wrongWork.WorkID = "other-work"
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: wrongWork, Confirmed: true}).OK)
	stored := fixture.store.runs[run.ID]
	stored.Status = work.RunFailed
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.runs[run.ID] = run
	fixture.store.setSnapshotFailure(true)
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.setSnapshotFailure(false)
	fixture.store.overrideSnapshot("not a snapshot")
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.clearSnapshotOverride()
	fixture.store.mu.Lock()
	savedJSON := fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON
	fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON = "{"
	fixture.store.mu.Unlock()
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.mu.Lock()
	fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON = savedJSON
	fixture.store.mu.Unlock()
	stored = fixture.store.runs[run.ID]
	stored.SourceRevision = "changed-base"
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.runs[run.ID] = run
	stored = fixture.store.runs[run.ID]
	stored.ProjectID = "missing-project"
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.runs[run.ID] = run
	fixture.store.overrideProjectID("not a project")
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.store.clearProjectIDOverride()
	fixture.clock.Set(time.Time{})
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.clock.Set(fixture.at)
	originalIDs := fixture.orchestrator.ids
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{""}}
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{"receipt-id", ""}}
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true}).OK)
	fixture.orchestrator.ids = originalIDs
}

func TestAccept_Orchestrator_Accept_Ugly(t *testing.T) {
	var orchestrator *Orchestrator
	core.AssertFalse(t, orchestrator.Accept(context.Background(), workspace.AcceptRequest{}).OK)
	fixture := newOrchestratorFixture(t)
	core.AssertFalse(t, fixture.orchestrator.Accept(nil, workspace.AcceptRequest{Confirmed: true}).OK)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	core.AssertFalse(t, fixture.orchestrator.Accept(cancelled, workspace.AcceptRequest{Confirmed: true}).OK)
	core.AssertTrue(t, fixture.orchestrator.Close().OK)
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Confirmed: true}).OK)
}

func TestAcceptOrchestratorAcceptRequiresExistingIdempotentReceipt(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	run.Status = work.RunAccepted
	run.AcceptedRevision = run.DurableRevision
	fixture.store.runs[run.ID] = run
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{
		Review: workspace.ChangeReview{WorkID: run.WorkID, RunID: run.ID}, Confirmed: true,
	})
	core.AssertFalse(t, result.OK)
	fixture.store.setSnapshotFailure(true)
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{
		Review: workspace.ChangeReview{WorkID: run.WorkID, RunID: run.ID}, Confirmed: true,
	}).OK)
	fixture.store.setSnapshotFailure(false)
	fixture.store.overrideSnapshot("not a snapshot")
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{
		Review: workspace.ChangeReview{WorkID: run.WorkID, RunID: run.ID}, Confirmed: true,
	}).OK)
	fixture.store.clearSnapshotOverride()
}

func TestAcceptOrchestratorReviewCleanupFailurePersistsRecoveryEvent(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	fixture.git.setFailure(func(command workspace.Command) bool {
		return orchestratorWorkspaceCommandHasArgument(command, "log") ||
			orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
				(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})

	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, result.OK)
	found := false
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID != run.ID || event.Kind != "review_cleanup_retained" {
			continue
		}
		var receipt workspace.RecoveryReceipt
		decoded := core.JSONUnmarshalString(event.DetailJSON, &receipt)
		core.AssertTrue(t, decoded.OK, decoded.Error())
		core.AssertEqual(t, "review", receipt.Kind)
		core.AssertEqual(t, run.ID, receipt.RunID)
		core.AssertTrue(t, receipt.ReviewID != "")
		core.AssertTrue(t, receipt.Branch != "")
		core.AssertTrue(t, receipt.Worktree != "")
		core.AssertEqual(t, receipt.Worktree, event.Detail)
		core.AssertContains(t, result.Error(), receipt.Worktree)
		found = true
	}
	fixture.store.mu.Unlock()
	core.AssertTrue(t, found)
}

func TestAcceptOrchestratorReviewCleanupEventStoreFailureReturnsExactRecovery(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	fixture.git.setFailure(func(command workspace.Command) bool {
		return orchestratorWorkspaceCommandHasArgument(command, "log") ||
			orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
				(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})
	attempted := false
	var attemptedEventIDs []string
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Event != nil && commit.Event.Kind == "review_cleanup_retained" {
			attemptedEventIDs = append(attemptedEventIDs, commit.Event.ID)
		}
	}
	fixture.store.failNext(func(commit Commit) bool {
		if commit.Event != nil && commit.Event.Kind == "review_cleanup_retained" {
			attempted = true
			return true
		}
		return false
	})

	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, result.OK)
	core.AssertTrue(t, attempted)
	recoveryResult := fixture.manager.Recovery(run.ID)
	core.AssertTrue(t, recoveryResult.OK, recoveryResult.Error())
	recoveries := recoveryResult.Value.([]workspace.RecoveryReceipt)
	core.AssertEqual(t, 1, len(recoveries))
	core.AssertContains(t, result.Error(), recoveries[0].Worktree)
	core.AssertContains(t, result.Error(), core.JSONMarshalString(recoveries[0]))
	core.AssertEqual(t, 2, len(attemptedEventIDs))
	if len(attemptedEventIDs) == 2 {
		core.AssertEqual(t, attemptedEventIDs[0], attemptedEventIDs[1])
	}
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			if len(attemptedEventIDs) != 0 {
				core.AssertEqual(t, attemptedEventIDs[0], event.ID)
			}
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAcceptOrchestratorReviewCleanupRecoveryDeduplicatesExactReceipt(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	fixture.git.setFailure(func(command workspace.Command) bool {
		return orchestratorWorkspaceCommandHasArgument(command, "log") ||
			orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
				(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})

	first := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, first.OK)
	firstEventID := ""
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			firstEventID = event.ID
		}
	}
	fixture.store.mu.Unlock()
	core.AssertTrue(t, firstEventID != "")
	second := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, second.OK)
	core.AssertContains(t, second.Error(), "retained review cleanup")
	recoveryResult := fixture.manager.Recovery(run.ID)
	core.AssertTrue(t, recoveryResult.OK, recoveryResult.Error())
	core.AssertEqual(t, 1, len(recoveryResult.Value.([]workspace.RecoveryReceipt)))
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			core.AssertEqual(t, firstEventID, event.ID)
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAcceptOrchestratorCleanupRecoveryUsesSingleFlusher(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	receipt := workspace.RecoveryReceipt{
		Kind: "review", ProjectID: run.ProjectID, WorkID: run.WorkID, RunID: run.ID,
		RunNumber: run.Number, WorkspaceRunID: run.ID, ReviewID: "single-flusher-review",
		Branch: run.Branch, Worktree: run.Worktree,
	}
	firstCommit := make(chan struct{})
	releaseFirst := make(chan struct{})
	overlappingCommit := make(chan struct{}, 1)
	var attemptsMu sync.Mutex
	attempts := 0
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Event == nil || commit.Event.Kind != "review_cleanup_retained" {
			return
		}
		attemptsMu.Lock()
		attempts++
		attempt := attempts
		attemptsMu.Unlock()
		if attempt == 1 {
			close(firstCommit)
			<-releaseFirst
			return
		}
		select {
		case overlappingCommit <- struct{}{}:
		default:
		}
	}
	fixture.ids.mu.Lock()
	idCountBefore := fixture.ids.number
	fixture.ids.mu.Unlock()
	results := make(chan core.Result, 2)
	go func() {
		results <- fixture.orchestrator.persistCleanupRecovery(run, receipt, "review_cleanup_retained", false, "")
	}()
	select {
	case <-firstCommit:
	case <-time.After(5 * time.Second):
		t.Fatal("first retained cleanup commit did not start")
	}
	secondStarted := make(chan struct{})
	go func() {
		close(secondStarted)
		results <- fixture.orchestrator.persistCleanupRecovery(run, receipt, "review_cleanup_retained", false, "")
	}()
	<-secondStarted
	overlapped := false
	select {
	case <-overlappingCommit:
		overlapped = true
	case <-time.After(200 * time.Millisecond):
	}
	close(releaseFirst)
	first := <-results
	second := <-results
	fixture.store.mu.Lock()
	fixture.store.beforeCommit = nil
	fixture.store.mu.Unlock()
	core.AssertFalse(t, overlapped)
	core.AssertTrue(t, first.OK, first.Error())
	core.AssertTrue(t, second.OK, second.Error())
	core.AssertEqual(t, first.Value.(work.Event).ID, second.Value.(work.Event).ID)
	attemptsMu.Lock()
	commitAttempts := attempts
	attemptsMu.Unlock()
	core.AssertEqual(t, 1, commitAttempts)
	fixture.ids.mu.Lock()
	idCountAfter := fixture.ids.number
	fixture.ids.mu.Unlock()
	core.AssertEqual(t, idCountBefore+1, idCountAfter)
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAcceptOrchestratorReviewCleanupRecoveryFailsClosedUntilCloseRetry(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	cleanupShouldFail := false
	var attemptedEventIDs []string
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed" {
			cleanupShouldFail = true
		}
		if commit.Event != nil && commit.Event.Kind == "review_cleanup_retained" {
			attemptedEventIDs = append(attemptedEventIDs, commit.Event.ID)
		}
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed"
	})
	fixture.store.mu.Lock()
	fixture.store.failCommit = func(commit Commit) bool {
		return commit.Event != nil && commit.Event.Kind == "review_cleanup_retained"
	}
	fixture.store.mu.Unlock()
	fixture.git.setFailure(func(command workspace.Command) bool {
		return cleanupShouldFail && orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
			(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})

	reviewed := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, reviewed.OK)
	recoveryResult := fixture.manager.Recovery(run.ID)
	core.AssertTrue(t, recoveryResult.OK, recoveryResult.Error())
	recoveries := recoveryResult.Value.([]workspace.RecoveryReceipt)
	core.AssertEqual(t, 1, len(recoveries))
	if len(recoveries) == 0 {
		return
	}
	receiptJSON := core.JSONMarshalString(recoveries[0])
	core.AssertContains(t, reviewed.Error(), receiptJSON)
	firstClose := fixture.orchestrator.Close()
	core.AssertFalse(t, firstClose.OK)
	core.AssertContains(t, firstClose.Error(), receiptJSON)
	fixture.server.mu.Lock()
	serverClosed := fixture.server.closed
	fixture.server.mu.Unlock()
	fixture.launcher.mu.Lock()
	launcherClosed := fixture.launcher.closed
	fixture.launcher.mu.Unlock()
	core.AssertFalse(t, serverClosed)
	core.AssertFalse(t, launcherClosed)

	fixture.store.mu.Lock()
	fixture.store.failCommit = nil
	fixture.store.mu.Unlock()
	secondClose := fixture.orchestrator.Close()
	core.AssertTrue(t, secondClose.OK, secondClose.Error())
	core.AssertTrue(t, len(attemptedEventIDs) >= 2)
	if len(attemptedEventIDs) != 0 {
		for _, eventID := range attemptedEventIDs {
			core.AssertEqual(t, attemptedEventIDs[0], eventID)
		}
	}
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			core.AssertEqual(t, attemptedEventIDs[0], event.ID)
			core.AssertEqual(t, receiptJSON, event.DetailJSON)
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAcceptOrchestratorOuterDeferredCleanupEventIdentityFailureRetainsUntilClose(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	cleanupShouldFail := false
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed" {
			cleanupShouldFail = true
		}
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Event != nil && commit.Event.Kind == "changes_reviewed"
	})
	fixture.git.setFailure(func(command workspace.Command) bool {
		return cleanupShouldFail && orchestratorWorkspaceCommandHasArgument(command, "worktree") &&
			(orchestratorWorkspaceCommandHasArgument(command, "remove") || orchestratorWorkspaceCommandHasArgument(command, "list"))
	})
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{"acceptance-id", "changes-event-id", ""}}

	result := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertFalse(t, result.OK)
	core.AssertContains(t, result.Error(), "empty event ID")
	recoveryResult := fixture.manager.Recovery(run.ID)
	core.AssertTrue(t, recoveryResult.OK, recoveryResult.Error())
	recoveries := recoveryResult.Value.([]workspace.RecoveryReceipt)
	core.AssertEqual(t, 1, len(recoveries))
	if len(recoveries) == 0 {
		return
	}
	receiptJSON := core.JSONMarshalString(recoveries[0])
	core.AssertContains(t, result.Error(), receiptJSON)
	core.AssertTrue(t, fixture.orchestrator.Close().OK)
	retained := 0
	fixture.store.mu.Lock()
	for _, event := range fixture.store.events {
		if event.RunID == run.ID && event.Kind == "review_cleanup_retained" {
			core.AssertEqual(t, "acceptance-fallback-id", event.ID)
			core.AssertEqual(t, receiptJSON, event.DetailJSON)
			retained++
		}
	}
	fixture.store.mu.Unlock()
	core.AssertEqual(t, 1, retained)
}

func TestAcceptStoreFailureRetainsAuthorizedSourceForReceiptReconciliation(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	fixture.store.failNext(func(commit Commit) bool { return commit.Acceptance != nil })
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertFalse(t, result.OK)
	core.AssertContains(t, result.Error(), "reconciliation")
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 0, orchestratorAcceptanceCount(fixture.store, "accepted"))
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "prepared"))
}

func TestAcceptStoreFailureReconcilesMatchingDurableDecision(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Run == nil || commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
			return
		}
		fixture.store.mu.Lock()
		fixture.store.runs[commit.Run.ID] = *commit.Run
		fixture.store.acceptances = append(fixture.store.acceptances, *commit.Acceptance)
		if commit.Event != nil {
			fixture.store.events = append(fixture.store.events, *commit.Event)
		}
		fixture.store.beforeCommit = nil
		fixture.store.mu.Unlock()
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
	})
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertTrue(t, result.OK, result.Error())
	core.AssertEqual(t, "accepted", result.Value.(work.Acceptance).Status)
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "accepted"))
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	core.AssertEqual(t, work.RunAccepted, fixture.store.runs[run.ID].Status)
}

func TestAcceptAmbiguousCommitDoesNotRollbackMatchingAcceptedRunWhenReceiptReadFails(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Run == nil || commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
			return
		}
		fixture.store.mu.Lock()
		fixture.store.runs[commit.Run.ID] = *commit.Run
		fixture.store.acceptances = append(fixture.store.acceptances, *commit.Acceptance)
		if commit.Event != nil {
			fixture.store.events = append(fixture.store.events, *commit.Event)
		}
		fixture.store.commits = append(fixture.store.commits, commit)
		fixture.store.snapshotFail = true
		fixture.store.beforeCommit = nil
		fixture.store.mu.Unlock()
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
	})
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertFalse(t, result.OK)
	core.AssertContains(t, result.Error(), "ambiguous")
	core.AssertEqual(t, work.RunAccepted, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "accepted"))
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
}

func TestAcceptAmbiguousCommitDoesNotRollbackWhenRunOutcomeCannotBeRead(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
			return
		}
		fixture.store.mu.Lock()
		fixture.store.runSet = true
		fixture.store.runValue = "temporarily unreadable run"
		fixture.store.beforeCommit = nil
		fixture.store.mu.Unlock()
	}
	fixture.store.failNext(func(commit Commit) bool {
		return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
	})
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertFalse(t, result.OK)
	core.AssertContains(t, result.Error(), "ambiguous")
	fixture.store.clearRunOverride()
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 0, orchestratorAcceptanceCount(fixture.store, "accepted"))
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
}

func TestAcceptAmbiguousCommitRetainsSourceForUnreadableOrMismatchedDurableOutcomes(t *testing.T) {
	t.Run("missing run", func(t *testing.T) {
		fixture := newOrchestratorFixture(t)
		project, run := orchestratorCompletedAcceptanceRun(t, fixture)
		review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
		fixture.store.beforeCommit = func(commit Commit) {
			if commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
				return
			}
			fixture.store.mu.Lock()
			delete(fixture.store.runs, run.ID)
			fixture.store.beforeCommit = nil
			fixture.store.mu.Unlock()
		}
		fixture.store.failNext(func(commit Commit) bool {
			return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
		})
		result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
		core.AssertFalse(t, result.OK)
		core.AssertContains(t, result.Error(), "ambiguous")
		fixture.store.runs[run.ID] = run
		core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	})
	t.Run("non-completed run", func(t *testing.T) {
		fixture := newOrchestratorFixture(t)
		project, run := orchestratorCompletedAcceptanceRun(t, fixture)
		review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
		fixture.store.beforeCommit = func(commit Commit) {
			if commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
				return
			}
			fixture.store.mu.Lock()
			stored := fixture.store.runs[run.ID]
			stored.Status = work.RunRejected
			fixture.store.runs[run.ID] = stored
			fixture.store.beforeCommit = nil
			fixture.store.mu.Unlock()
		}
		fixture.store.failNext(func(commit Commit) bool {
			return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
		})
		result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
		core.AssertFalse(t, result.OK)
		core.AssertContains(t, result.Error(), "ambiguous")
		core.AssertEqual(t, work.RunRejected, fixture.store.runs[run.ID].Status)
		core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	})
	t.Run("mismatched receipt", func(t *testing.T) {
		fixture := newOrchestratorFixture(t)
		project, run := orchestratorCompletedAcceptanceRun(t, fixture)
		review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
		fixture.store.beforeCommit = func(commit Commit) {
			if commit.Run == nil || commit.Acceptance == nil || commit.Acceptance.Status != "accepted" {
				return
			}
			fixture.store.mu.Lock()
			fixture.store.runs[commit.Run.ID] = *commit.Run
			mismatched := *commit.Acceptance
			mismatched.ResultRevision = review.SourceRevision
			fixture.store.acceptances = append(fixture.store.acceptances, mismatched)
			fixture.store.beforeCommit = nil
			fixture.store.mu.Unlock()
		}
		fixture.store.failNext(func(commit Commit) bool {
			return commit.Acceptance != nil && commit.Acceptance.Status == "accepted"
		})
		result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
		core.AssertFalse(t, result.OK)
		core.AssertContains(t, result.Error(), "ambiguous")
		core.AssertEqual(t, work.RunAccepted, fixture.store.runs[run.ID].Status)
		core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	})
}

func TestAcceptConcurrentCallsKeepWinningReceiptAndResult(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	firstCommit := make(chan struct{})
	secondCommit := make(chan struct{})
	releaseFirst := make(chan struct{})
	var once sync.Once
	fixture.store.beforeCommit = func(commit Commit) {
		if commit.Acceptance == nil {
			return
		}
		blocked := false
		once.Do(func() {
			blocked = true
			close(firstCommit)
		})
		if blocked {
			select {
			case <-secondCommit:
			case <-time.After(500 * time.Millisecond):
			}
			<-releaseFirst
			return
		}
		select {
		case <-secondCommit:
		default:
			close(secondCommit)
		}
	}
	results := make(chan core.Result, 2)
	request := workspace.AcceptRequest{Review: review, Confirmed: true}
	go func() { results <- fixture.orchestrator.Accept(context.Background(), request) }()
	<-firstCommit
	go func() { results <- fixture.orchestrator.Accept(context.Background(), request) }()
	select {
	case <-secondCommit:
	case <-time.After(750 * time.Millisecond):
	}
	close(releaseFirst)
	first := <-results
	second := <-results
	core.AssertTrue(t, first.OK, first.Error())
	core.AssertTrue(t, second.OK, second.Error())
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "accepted"))
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
	core.AssertEqual(t, work.RunAccepted, fixture.store.runs[run.ID].Status)
}

func TestAcceptReturnedValidationMutationCannotAuthorizeApply(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	queueResult := queue.NewController(queue.Policy{
		Version: 1, Dispatch: queue.DispatchConfig{DefaultAgent: "fake", GlobalConcurrency: 1, TimeoutMinutes: 60,
			Validation: []queue.Command{{Command: "git", Args: []string{"rev-parse", "--verify", "refs/heads/missing"}}}},
		Concurrency: map[string]queue.ConcurrencyLimit{"fake": {Total: 1}}, Rates: map[string]queue.RateConfig{}, Providers: map[string]queue.NativeConfig{},
	}, fixture.store.queue, nil)
	core.AssertTrue(t, queueResult.OK, queueResult.Error())
	fixture.orchestrator.queue = queueResult.Value.(*queue.Controller)
	reviewResult := fixture.orchestrator.ReviewChanges(context.Background(), run.ID)
	core.AssertTrue(t, reviewResult.OK, reviewResult.Error())
	review := reviewResult.Value.(workspace.ChangeReview)
	core.AssertFalse(t, review.Validation[0].Passed)
	before := orchestratorAcceptanceSourceSnapshot(t, project.RepositoryRoot)
	review.Validation[0].Passed = true
	review.Validation[0].Command.Args[0] = "status"
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertFalse(t, result.OK)
	core.AssertEqual(t, before, orchestratorAcceptanceSourceSnapshot(t, project.RepositoryRoot))
}

func TestAcceptDurableReviewSurvivesManagerRestart(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	review := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	root := core.PathDir(core.PathDir(project.ClonePath))
	files, filesErr := coreio.NewSandboxed(root)
	if filesErr != nil {
		t.Fatalf("NewSandboxed failed: %s", filesErr)
	}
	// The medium holds an open handle on root (an os.Root); Windows won't
	// let TempDir remove a directory with one open. Cleanups run LIFO, so
	// this closes it before TempDir's RemoveAll.
	t.Cleanup(func() { _ = files.(interface{ Close() error }).Close() })
	reopenedResult := workspace.NewManager(workspace.ManagerOptions{
		Root: root, Files: files, Git: fixture.git, Server: fixture.server,
		IDs: fixture.ids.New, Now: fixture.clock.Now,
	})
	core.AssertTrue(t, reopenedResult.OK, reopenedResult.Error())
	fixture.orchestrator.workspaces = reopenedResult.Value.(*workspace.Manager)
	result := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: review, Confirmed: true})
	core.AssertTrue(t, result.OK, result.Error())
	core.AssertEqual(t, review.ResultRevision, orchestratorRunGit(t, project.RepositoryRoot, "rev-parse", "HEAD"))
}

func TestAcceptSupersededOrTamperedDurableReviewCannotApply(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	project, run := orchestratorCompletedAcceptanceRun(t, fixture)
	first := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	second := fixture.orchestrator.ReviewChanges(context.Background(), run.ID).Value.(workspace.ChangeReview)
	before := orchestratorAcceptanceSourceSnapshot(t, project.RepositoryRoot)
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: first, Confirmed: true}).OK)
	tampered := second
	tampered.Diff = core.Concat(tampered.Diff, "tampered")
	core.AssertFalse(t, fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: tampered, Confirmed: true}).OK)
	core.AssertEqual(t, before, orchestratorAcceptanceSourceSnapshot(t, project.RepositoryRoot))
	accepted := fixture.orchestrator.Accept(context.Background(), workspace.AcceptRequest{Review: second, Confirmed: true})
	core.AssertTrue(t, accepted.OK, accepted.Error())
}

func TestAccept_Orchestrator_Reject_Good(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	core.AssertTrue(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	result := fixture.orchestrator.Reject(context.Background(), run.ID)
	core.AssertTrue(t, result.OK, result.Error())
	receipt := result.Value.(work.Acceptance)
	core.AssertEqual(t, "rejected", receipt.Status)
	core.AssertEqual(t, work.RunRejected, fixture.store.runs[run.ID].Status)
	core.AssertEqual(t, 1, orchestratorAcceptanceCount(fixture.store, "rejected"))
}

func TestAccept_Orchestrator_Reject_Bad(t *testing.T) {
	var orchestrator *Orchestrator
	core.AssertFalse(t, orchestrator.Reject(context.Background(), "run").OK)
	fixture := newOrchestratorFixture(t)
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), "missing").OK)
	_, run := orchestratorCompletedAcceptanceRun(t, fixture)
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	core.AssertEqual(t, work.RunCompleted, fixture.store.runs[run.ID].Status)
	fixture.store.overrideRun("not a run")
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.store.clearRunOverride()
	stored := fixture.store.runs[run.ID]
	stored.Status = work.RunFailed
	fixture.store.runs[run.ID] = stored
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.store.runs[run.ID] = run
	core.AssertTrue(t, fixture.orchestrator.ReviewChanges(context.Background(), run.ID).OK)
	fixture.store.setSnapshotFailure(true)
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.store.setSnapshotFailure(false)
	fixture.store.overrideSnapshot("not a snapshot")
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.store.clearSnapshotOverride()
	fixture.store.mu.Lock()
	savedJSON := fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON
	fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON = "{"
	fixture.store.mu.Unlock()
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.store.mu.Lock()
	fixture.store.acceptances[len(fixture.store.acceptances)-1].ValidationJSON = savedJSON
	fixture.store.mu.Unlock()
	fixture.clock.Set(time.Time{})
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.clock.Set(fixture.at)
	originalIDs := fixture.orchestrator.ids
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{""}}
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.orchestrator.ids = &acceptanceSequenceIDs{values: []string{"receipt-id", ""}}
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
	fixture.orchestrator.ids = originalIDs
	fixture.store.failNext(func(commit Commit) bool { return commit.Acceptance != nil && commit.Acceptance.Status == "rejected" })
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), run.ID).OK)
}

func TestAccept_Orchestrator_Reject_Ugly(t *testing.T) {
	fixture := newOrchestratorFixture(t)
	core.AssertFalse(t, fixture.orchestrator.Reject(nil, "run").OK)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	core.AssertFalse(t, fixture.orchestrator.Reject(cancelled, "run").OK)
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), " ").OK)
	core.AssertTrue(t, fixture.orchestrator.Close().OK)
	core.AssertFalse(t, fixture.orchestrator.Reject(context.Background(), "run").OK)
}

// assertNamesWorktree checks that err identifies the retained worktree,
// accepting either spelling the guard can legitimately produce.
//
// The blocked-review path formats a JSON receipt, so a Windows path reaches it
// with every separator doubled ("C:\\Users\\..."). The invalid-recovery
// path formats the worktree directly, so the same path arrives bare. Both are
// correct messages; which one you get depends on which guard fired, and the
// test's claim is only that the error NAMES the worktree.
//
// On POSIX the two forms are byte-identical — a path with no backslashes has
// nothing to escape — which is why a single raw comparison passed on every
// required lane while being wrong for half the cases.
func assertNamesWorktree(t *testing.T, err, worktree string) {
	t.Helper()
	if core.Contains(err, worktree) || core.Contains(err, jsonEmbedded(worktree)) {
		return
	}
	t.Fatalf("error does not name the retained worktree in either form.\n error:    %s\n raw:      %s\n encoded:  %s",
		err, worktree, jsonEmbedded(worktree))
}

// jsonEmbedded renders value as it appears INSIDE a JSON document — the
// encoded form with its surrounding quotes removed.
func jsonEmbedded(value string) string {
	encoded := core.JSONMarshalString(value)
	return core.TrimSuffix(core.TrimPrefix(encoded, `"`), `"`)
}

// TestAcceptOrchestrator_assertNamesWorktree_Ugly pins BOTH message shapes the
// guard produces, on any runner, so the Windows behaviour is provable from a
// POSIX one.
//
// This exists because a first attempt fixed the JSON-encoded shape and broke
// the bare one: the group key is a receipt blob for the blocked-review guard
// and the worktree path itself for the invalid-recovery guard, so no single
// encoding is right for both.
func TestAcceptOrchestrator_assertNamesWorktree_Ugly(t *testing.T) {
	const worktree = `C:\Users\RUNNER~1\Temp\retained review worktree`

	// Shape 1 — the path formatted bare into the message.
	assertNamesWorktree(t, "cleanup recovery is invalid for "+worktree+": bad JSON", worktree)

	// Shape 2 — the path inside a JSON receipt, separators doubled.
	assertNamesWorktree(t, `blocked by retained review cleanup recovery {"Worktree":"`+
		jsonEmbedded(worktree)+`"}`, worktree)

	// And a message naming a DIFFERENT worktree must not satisfy either form,
	// or the assertion would pass on anything.
	other := `C:\Users\RUNNER~1\Temp\some other worktree`
	if core.Contains(other, worktree) || core.Contains(jsonEmbedded(other), jsonEmbedded(worktree)) {
		t.Fatal("fixture paths overlap; the negative case below proves nothing")
	}
}

// TestAcceptOrchestrator_jsonEmbedded_Ugly pins both halves of the escaping,
// on any platform, so the Windows case is provable from a POSIX runner.
func TestAcceptOrchestrator_jsonEmbedded_Ugly(t *testing.T) {
	// The case the helper exists for: JSON doubles every separator, so a
	// needle searched for inside an encoded receipt has to be doubled too.
	windows := `C:\Users\RUNNER~1\Temp\retained review worktree`
	if got, want := jsonEmbedded(windows), `C:\\Users\\RUNNER~1\\Temp\\retained review worktree`; got != want {
		t.Fatalf("jsonEmbedded(windows path) = %q, want %q", got, want)
	}

	// And the reason this only ever failed on one platform: a POSIX path has
	// nothing to escape, so the raw and encoded forms are identical and the
	// old assertion passed for free.
	posix := "/tmp/retained review worktree"
	if got := jsonEmbedded(posix); got != posix {
		t.Fatalf("jsonEmbedded(posix path) = %q, want it unchanged", got)
	}

	// A quote inside the value is escaped rather than terminating the string,
	// and the surrounding quotes are stripped either way.
	if got, want := jsonEmbedded(`a"b`), `a\"b`; got != want {
		t.Fatalf("jsonEmbedded(quoted) = %q, want %q", got, want)
	}
}
