// SPDX-License-Identifier: EUPL-1.2

// Package workspace owns source review and isolated Git worktrees for agents.
package workspace

import (
	"context"
	"sync"
	"time"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/agent/gitserver"
	"github.com/dappcore/go-inference/go/agent/work"
	coreio "github.com/dappcore/go-io/go"
)

const (
	lemIdentityName               = "LEM Agent"
	lemIdentityEmail              = "lem@localhost"
	defaultWorktreeCleanupTimeout = 5 * time.Second
)

// SourceReview is a mutation-free description of a selected source directory.
type SourceReview struct {
	Path           string
	Root           string
	Branch         string
	ProposedBranch string
	Revision       string
	CommitIdentity string
	Git            bool
	Clean          bool
	Detached       bool
	Included       []string
	IncludedHash   string

	identityName  string
	identityEmail string
}

// RegisterRequest confirms source review and private-repository registration.
type RegisterRequest struct {
	ProjectID            string
	SourcePath           string
	RepositoryName       string
	EnableGit            bool
	Confirmed            bool
	ExpectedIncludedHash string
}

// RunWorkspace is an isolated checkout leased to one native provider attempt.
type RunWorkspace struct {
	Project         work.Project
	RunID           string
	Branch          string
	Path            string
	BaseRevision    string
	DurableRevision string
}

// Capture reports whether run changes were committed and durably pushed.
type Capture struct {
	Revision        string
	DurableRevision string
	Changed         bool
	Pushed          bool
	Retained        bool
	Summary         string
}

// RecoveryReceipt identifies one retained provisional worktree that can be queried and abandoned safely.
type RecoveryReceipt struct {
	Kind           string
	ProjectID      string
	WorkID         string
	RunID          string
	RunNumber      int
	WorkspaceRunID string
	ReviewID       string
	Branch         string
	Worktree       string
}

// ManagerOptions injects the local medium, Git runner, and private Git service.
type ManagerOptions struct {
	Root           string
	Files          coreio.Medium
	Git            Runner
	Server         gitserver.Service
	IDs            func() string
	Now            func() time.Time
	CleanupTimeout time.Duration
}

// Manager owns cached repositories and per-run worktree leases.
type Manager struct {
	root           string
	files          coreio.Medium
	git            Runner
	server         gitserver.Service
	ids            func() string
	now            func() time.Time
	cleanupTimeout time.Duration

	mu         sync.Mutex
	leases     map[string]RunWorkspace
	durable    map[string]bool
	reviews    map[string]provisionalReview
	recoveries map[string]recoveryOwnership
}

type provisionalReview struct {
	projectID string
	workID    string
	runID     string
	runNumber int
	reviewID  string
	branch    string
	path      string
	clone     string
	relative  string
}

type recoveryOwnership struct {
	receipt      RecoveryReceipt
	clone        string
	relative     string
	removeBranch bool
}

// NewManager validates the internal workspace boundary and its dependencies.
func NewManager(options ManagerOptions) core.Result {
	if options.Files == nil || options.Git == nil || options.Server == nil || options.IDs == nil || options.Now == nil {
		return core.Fail(core.NewError("agent workspace manager requires files, Git, server, IDs, and clock dependencies"))
	}
	if options.CleanupTimeout < 0 {
		return core.Fail(core.NewError("agent workspace manager cleanup timeout cannot be negative"))
	}
	if options.CleanupTimeout == 0 {
		options.CleanupTimeout = defaultWorktreeCleanupTimeout
	}
	rootResult := canonicalDirectory(options.Root)
	if !rootResult.OK {
		return core.Fail(core.E("workspace.NewManager", "invalid internal workspace root", rootResult.Err()))
	}
	root := rootResult.String()
	if ensureErr := options.Files.EnsureDir(""); ensureErr != nil {
		return core.Fail(core.E("workspace.NewManager", "failed to open internal workspace medium", ensureErr))
	}
	return core.Ok(&Manager{
		root:           root,
		files:          options.Files,
		git:            options.Git,
		server:         options.Server,
		ids:            options.IDs,
		now:            options.Now,
		cleanupTimeout: options.CleanupTimeout,
		leases:         make(map[string]RunWorkspace),
		durable:        make(map[string]bool),
		reviews:        make(map[string]provisionalReview),
		recoveries:     make(map[string]recoveryOwnership),
	})
}

// Recovery returns detached cleanup identities retained for one run.
func (manager *Manager) Recovery(runID string) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	runID = core.Trim(runID)
	if runID == "" {
		return core.Fail(core.NewError("agent workspace recovery query requires a run ID"))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	receipts := make([]RecoveryReceipt, 0)
	for _, ownership := range manager.recoveries {
		if ownership.receipt.RunID == runID {
			receipts = append(receipts, ownership.receipt)
		}
	}
	core.SliceSortFunc(receipts, func(left, right RecoveryReceipt) bool {
		if left.Kind != right.Kind {
			return left.Kind < right.Kind
		}
		if left.ReviewID != right.ReviewID {
			return left.ReviewID < right.ReviewID
		}
		return left.Worktree < right.Worktree
	})
	return core.Ok(receipts)
}

// AbandonRecovery retries verified cleanup for one exact retained identity.
func (manager *Manager) AbandonRecovery(ctx context.Context, receipt RecoveryReceipt) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace recovery cleanup context is required"))
	}
	if err := ctx.Err(); err != nil {
		return core.Fail(core.E("workspace.Manager.AbandonRecovery", "recovery cleanup context is done", err))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	ownership, exists := manager.recoveries[recoveryKey(receipt)]
	if exists && !sameRecoveryReceipt(ownership.receipt, receipt) {
		return core.Fail(core.NewError("agent workspace recovery receipt differs from retained ownership"))
	}
	if validated := manager.validateRecoveryLiveOwner(receipt, exists); !validated.OK {
		return validated
	}
	if !exists {
		resolved := manager.resolveRecovery(receipt)
		if !resolved.OK {
			return resolved
		}
		ownership = resolved.Value.(recoveryOwnership)
		manager.registerRecovery(ownership)
	}
	return manager.cleanupRecovery(ownership)
}

func recoveryKey(receipt RecoveryReceipt) string {
	return core.Join("\x00", receipt.Kind, receipt.RunID, receipt.ReviewID, receipt.Worktree)
}

func sameRecoveryReceipt(left, right RecoveryReceipt) bool {
	return left.Kind == right.Kind && left.ProjectID == right.ProjectID && left.WorkID == right.WorkID &&
		left.RunID == right.RunID && left.RunNumber == right.RunNumber && left.WorkspaceRunID == right.WorkspaceRunID &&
		left.ReviewID == right.ReviewID && left.Branch == right.Branch && left.Worktree == right.Worktree
}

func (manager *Manager) validateRecoveryLiveOwner(receipt RecoveryReceipt, retained bool) core.Result {
	for _, lease := range manager.leases {
		if lease.Path != receipt.Worktree {
			continue
		}
		if !retained || receipt.Kind != "run" || lease.RunID != receipt.RunID || lease.Project.ID != receipt.ProjectID ||
			lease.Branch != receipt.Branch {
			return core.Fail(core.NewError("agent workspace recovery receipt targets an active workspace without exact retained ownership"))
		}
	}
	if review, exists := manager.reviews[receipt.Worktree]; exists {
		if !retained || receipt.Kind != "review" || review.projectID != receipt.ProjectID || review.workID != receipt.WorkID ||
			review.runID != receipt.RunID || review.runNumber != receipt.RunNumber || review.reviewID != receipt.ReviewID ||
			review.branch != receipt.Branch || review.path != receipt.Worktree {
			return core.Fail(core.NewError("agent workspace recovery receipt targets an active workspace without exact retained ownership"))
		}
	}
	return core.Ok(nil)
}

func (manager *Manager) registerRecovery(ownership recoveryOwnership) {
	manager.recoveries[recoveryKey(ownership.receipt)] = ownership
}

func (manager *Manager) clearRecoveryPath(path string) {
	for key, ownership := range manager.recoveries {
		if ownership.receipt.Worktree == path {
			delete(manager.recoveries, key)
		}
	}
}

func (manager *Manager) hasRecovery(runID string) bool {
	for _, ownership := range manager.recoveries {
		if ownership.receipt.RunID == runID {
			return true
		}
	}
	return false
}

func (manager *Manager) hasRecoveryKind(runID, kind string) bool {
	for _, ownership := range manager.recoveries {
		if ownership.receipt.RunID == runID && ownership.receipt.Kind == kind {
			return true
		}
	}
	return false
}

func (manager *Manager) resolveRecovery(receipt RecoveryReceipt) core.Result {
	if receipt.Kind != "run" && receipt.Kind != "review" {
		return core.Fail(core.NewError("agent workspace recovery kind must be run or review"))
	}
	for label, value := range map[string]string{
		"project ID": receipt.ProjectID, "run ID": receipt.RunID,
	} {
		if validated := pathSegment(label, value); !validated.OK {
			return validated
		}
	}
	if core.Trim(receipt.WorkID) == "" || branchComponent(receipt.WorkID) == "" {
		return core.Fail(core.NewError("agent workspace recovery Work ID cannot form a Git branch"))
	}
	if receipt.RunNumber <= 0 {
		return core.Fail(core.NewError("agent workspace recovery requires a positive run number"))
	}
	expectedPath := core.Result{}
	if receipt.Kind == "review" {
		if receipt.WorkspaceRunID != "" {
			return core.Fail(core.NewError("agent workspace review recovery cannot name a run workspace owner"))
		}
		if validated := pathSegment("review ID", receipt.ReviewID); !validated.OK {
			return validated
		}
		expectedBranch := core.Concat("lem/integration/", branchComponent(receipt.RunID), "/", branchComponent(receipt.ReviewID))
		if receipt.Branch != expectedBranch {
			return core.Fail(core.NewError("agent workspace review recovery branch differs from its identity"))
		}
		expectedPath = manager.internalPath(receipt.ProjectID, "reviews", receipt.RunID, receipt.ReviewID, "worktree")
	} else {
		if receipt.ReviewID != "" {
			return core.Fail(core.NewError("agent workspace run recovery branch differs from its identity"))
		}
		workspaceRunID := pathSegment("workspace run ID", receipt.WorkspaceRunID)
		if !workspaceRunID.OK {
			return workspaceRunID
		}
		expectedBranch := runBranch(receipt.WorkID, receipt.RunNumber)
		if !expectedBranch.OK || receipt.Branch != expectedBranch.String() {
			return core.Fail(core.NewError("agent workspace run recovery branch differs from its identity"))
		}
		expectedPath = manager.internalPath(receipt.ProjectID, "runs", receipt.WorkspaceRunID, "worktree")
	}
	if !expectedPath.OK || expectedPath.String() != receipt.Worktree {
		return core.Fail(core.NewError("agent workspace recovery worktree differs from its identity"))
	}
	cloneResult := manager.internalPath(receipt.ProjectID, "repo.git")
	relativeResult := manager.internalRelative(receipt.Worktree)
	if !cloneResult.OK || !relativeResult.OK {
		return core.Fail(core.NewError("agent workspace recovery paths are outside the internal root"))
	}
	return core.Ok(recoveryOwnership{
		receipt: receipt, clone: cloneResult.String(), relative: relativeResult.String(), removeBranch: true,
	})
}

// ReviewSource inspects a Git repository or ad-hoc folder without mutating it.
func (manager *Manager) ReviewSource(ctx context.Context, sourcePath string) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace review context is required"))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	return manager.reviewSource(ctx, sourcePath)
}

// Register seeds a confirmed source revision into private Git and a cached clone.
func (manager *Manager) Register(ctx context.Context, request RegisterRequest) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace registration context is required"))
	}
	if err := ctx.Err(); err != nil {
		return core.Fail(core.E("workspace.Manager.Register", "registration context is done", err))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()

	projectIDResult := pathSegment("project ID", request.ProjectID)
	if !projectIDResult.OK {
		return projectIDResult
	}
	projectID := projectIDResult.String()
	repositoryName := core.Trim(request.RepositoryName)
	if repositoryName == "" {
		return core.Fail(core.NewError("agent workspace repository name is required"))
	}
	if !request.Confirmed {
		return core.Fail(core.NewError("agent workspace registration requires explicit confirmation"))
	}
	expectedHash := core.Trim(request.ExpectedIncludedHash)
	if expectedHash == "" {
		return core.Fail(core.NewError("agent workspace registration requires the reviewed inclusion hash"))
	}

	reviewResult := manager.reviewSource(ctx, request.SourcePath)
	if !reviewResult.OK {
		return reviewResult
	}
	review := reviewResult.Value.(SourceReview)
	if review.IncludedHash != expectedHash {
		return core.Fail(core.NewError("agent workspace source changed after review; review it again before registration"))
	}
	if review.Git {
		if request.EnableGit {
			return core.Fail(core.NewError("agent workspace source is already a Git repository"))
		}
		if !review.Clean {
			return core.Fail(core.NewError("agent workspace source repository must be clean before registration"))
		}
		if review.Detached || review.Branch == "" {
			return core.Fail(core.NewError("agent workspace source repository must be on a branch before registration"))
		}
	} else {
		if !request.EnableGit {
			return core.Fail(core.NewError("agent workspace ad-hoc source requires confirmed Git enablement"))
		}
		initialized := manager.initializeAdHoc(ctx, review, projectID)
		if !initialized.OK {
			return initialized
		}
		reviewResult = manager.reviewSource(ctx, review.Root)
		if !reviewResult.OK {
			return reviewResult
		}
		review = reviewResult.Value.(SourceReview)
		if !review.Git || !review.Clean || review.Detached || review.IncludedHash != expectedHash {
			return core.Fail(core.NewError("agent workspace ad-hoc baseline does not match the confirmed review"))
		}
	}

	if started := manager.server.Start(ctx); !started.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to start private Git", started.Err()))
	}
	repositoryResult := manager.server.EnsureRepository(ctx, repositoryName)
	if !repositoryResult.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to ensure private repository", repositoryResult.Err()))
	}
	repository, ok := repositoryResult.Value.(gitserver.Repository)
	if !ok {
		return core.Fail(core.Errorf("agent workspace Git service returned %T instead of repository", repositoryResult.Value))
	}
	environmentResult := repositoryEnvironment(repository)
	if !environmentResult.OK {
		return environmentResult
	}
	environment := environmentResult.Value.([]string)
	seeded := manager.gitOutput(ctx, review.Root, environment,
		"push", "--force", repository.CloneURL,
		core.Concat(review.Revision, ":refs/heads/", review.Branch),
	)
	if !seeded.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to seed private repository", seeded.Err()))
	}

	projectDirectory := projectID
	if ensureErr := manager.files.EnsureDir(projectDirectory); ensureErr != nil {
		return core.Fail(core.E("workspace.Manager.Register", "failed to create cached project directory", ensureErr))
	}
	clonePathResult := manager.internalPath(projectID, "repo.git")
	if !clonePathResult.OK {
		return clonePathResult
	}
	clonePath := clonePathResult.String()
	cloneRelative := core.PathJoin(projectID, "repo.git")
	if manager.files.Exists(cloneRelative) {
		bare := manager.gitOutput(ctx, manager.root, environment, "--git-dir", clonePath, "rev-parse", "--is-bare-repository")
		if !bare.OK || core.Trim(bare.String()) != "true" {
			return core.Fail(core.NewError("agent workspace cached repository is not a valid bare Git repository"))
		}
	} else {
		cloned := manager.gitOutput(ctx, manager.root, environment, "clone", "--bare", "--no-tags", repository.CloneURL, clonePath)
		if !cloned.OK {
			return core.Fail(core.E("workspace.Manager.Register", "failed to create cached private clone", cloned.Err()))
		}
	}
	fetched := manager.gitOutput(ctx, manager.root, environment,
		"--git-dir", clonePath, "fetch", "--no-tags", repository.CloneURL,
		"+refs/heads/*:refs/remotes/lem/*",
	)
	if !fetched.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to synchronize cached private clone", fetched.Err()))
	}
	if configured := manager.configureCloneIdentity(ctx, clonePath, review.identityName, review.identityEmail); !configured.OK {
		return configured
	}
	verified := manager.gitOutput(ctx, manager.root, environment, "--git-dir", clonePath, "rev-parse", core.Concat(review.Revision, "^{commit}"))
	if !verified.OK || core.Trim(verified.String()) != review.Revision {
		return core.Fail(core.NewError("agent workspace cached clone does not contain the reviewed source revision"))
	}
	at := manager.now()
	if at.IsZero() {
		return core.Fail(core.NewError("agent workspace clock returned a zero registration time"))
	}
	return core.Ok(work.Project{
		ID:             projectID,
		SourcePath:     review.Path,
		RepositoryRoot: review.Root,
		SourceBranch:   review.Branch,
		SourceRevision: review.Revision,
		RepositoryName: repository.Name,
		ClonePath:      clonePath,
		CreatedAt:      at,
		UpdatedAt:      at,
	})
}

// PrepareRun creates a deterministic branch and isolated worktree for a run.
func (manager *Manager) PrepareRun(ctx context.Context, project work.Project, run work.Run) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace preparation context is required"))
	}
	if err := ctx.Err(); err != nil {
		return core.Fail(core.E("workspace.Manager.PrepareRun", "preparation context is done", err))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()

	validated := manager.validateRun(project, run, false)
	if !validated.OK {
		return validated
	}
	prepared := validated.Value.(RunWorkspace)
	if _, exists := manager.leases[prepared.RunID]; exists {
		return core.Fail(core.Errorf("agent workspace run %s already owns a worktree", prepared.RunID))
	}
	for _, lease := range manager.leases {
		if lease.Branch == prepared.Branch {
			return core.Fail(core.Errorf("agent workspace branch %s is already attached to %s", prepared.Branch, lease.Path))
		}
	}
	relativeResult := manager.internalRelative(prepared.Path)
	if !relativeResult.OK {
		return relativeResult
	}
	worktreeRelative := relativeResult.String()
	if manager.files.Exists(worktreeRelative) {
		return core.Fail(core.Errorf("agent workspace run path already exists: %s", prepared.Path))
	}

	repositoryResult := manager.server.EnsureRepository(ctx, project.RepositoryName)
	if !repositoryResult.OK {
		return core.Fail(core.E("workspace.Manager.PrepareRun", "failed to resolve private repository", repositoryResult.Err()))
	}
	repository, ok := repositoryResult.Value.(gitserver.Repository)
	if !ok {
		return core.Fail(core.Errorf("agent workspace Git service returned %T instead of repository", repositoryResult.Value))
	}
	environmentResult := repositoryEnvironment(repository)
	if !environmentResult.OK {
		return environmentResult
	}
	environment := environmentResult.Value.([]string)
	fetched := manager.gitOutput(ctx, manager.root, environment,
		"--git-dir", project.ClonePath, "fetch", "--no-tags", repository.CloneURL,
		core.Concat("+refs/heads/", project.SourceBranch, ":refs/remotes/lem/", project.SourceBranch),
	)
	if !fetched.OK {
		return core.Fail(core.E("workspace.Manager.PrepareRun", "failed to fetch source revision", fetched.Err()))
	}
	if ensureErr := manager.files.EnsureDir(core.PathDir(worktreeRelative)); ensureErr != nil {
		return core.Fail(core.E("workspace.Manager.PrepareRun", "failed to create run directory", ensureErr))
	}
	ownership := recoveryOwnership{
		receipt: RecoveryReceipt{
			Kind: "run", ProjectID: project.ID, WorkID: run.WorkID, RunID: run.ID,
			RunNumber: run.Number, WorkspaceRunID: run.ID, Branch: prepared.Branch, Worktree: prepared.Path,
		},
		clone: project.ClonePath, relative: worktreeRelative, removeBranch: true,
	}
	manager.leases[prepared.RunID] = prepared
	manager.durable[prepared.RunID] = false
	manager.registerRecovery(ownership)
	added := manager.gitOutput(ctx, manager.root, environment,
		"--git-dir", project.ClonePath, "worktree", "add", "-b", prepared.Branch,
		prepared.Path, project.SourceRevision,
	)
	if !added.OK {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.PrepareRun", added.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.PrepareRun", "failed to create isolated worktree", added.Err()))
	}
	base := manager.gitOutput(ctx, prepared.Path, nil, "rev-parse", "HEAD")
	if !base.OK {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.PrepareRun", base.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.PrepareRun", "failed to inspect prepared worktree", base.Err()))
	}
	prepared.BaseRevision = core.Trim(base.String())
	if prepared.BaseRevision != project.SourceRevision {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.PrepareRun", "prepared revision differs from the reviewed source", cleanup.Err()))
		}
		return core.Fail(core.NewError("agent workspace prepared revision differs from the reviewed source"))
	}
	manager.leases[prepared.RunID] = prepared
	manager.clearRecoveryPath(prepared.Path)
	return core.Ok(prepared)
}

// CaptureRun commits non-ignored run changes and pushes the branch durably.
func (manager *Manager) CaptureRun(ctx context.Context, workspace RunWorkspace) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace capture context is required"))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	leaseResult := manager.validLease(workspace)
	if !leaseResult.OK {
		return leaseResult
	}
	workspace = leaseResult.Value.(RunWorkspace)
	if err := ctx.Err(); err != nil {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Retained: true, Summary: core.Concat("capture context ended; worktree retained: ", err.Error())})
	}
	captureContext := ctx

	repositoryResult := manager.server.EnsureRepository(captureContext, workspace.Project.RepositoryName)
	if !repositoryResult.OK {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Retained: true, Summary: core.Concat("private repository unavailable: ", repositoryResult.Error())})
	}
	repository, ok := repositoryResult.Value.(gitserver.Repository)
	if !ok {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Retained: true, Summary: core.Sprintf("private Git returned %T instead of repository", repositoryResult.Value)})
	}
	environmentResult := repositoryEnvironment(repository)
	if !environmentResult.OK {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Retained: true, Summary: environmentResult.Error()})
	}
	environment := environmentResult.Value.([]string)
	status := manager.gitOutput(captureContext, workspace.Path, nil, "status", "--porcelain=v1")
	if !status.OK {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Retained: true, Summary: core.Concat("status failed: ", status.Error())})
	}
	changed := core.Trim(status.String()) != ""
	if changed {
		staged := manager.gitOutput(captureContext, workspace.Path, nil, "add", "--all")
		if !staged.OK {
			return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Changed: true, Retained: true, Summary: core.Concat("capture staging failed: ", staged.Error())})
		}
		if identity := manager.ensureCommitIdentity(captureContext, workspace.Path); !identity.OK {
			return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Changed: true, Retained: true, Summary: core.Concat("capture identity failed: ", identity.Error())})
		}
		committed := manager.gitOutput(captureContext, workspace.Path, nil, "commit", "-m", core.Concat("LEM run ", workspace.RunID, " capture"))
		if !committed.OK {
			return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Changed: true, Retained: true, Summary: core.Concat("capture commit failed: ", committed.Error())})
		}
	}
	revisionResult := manager.gitOutput(captureContext, workspace.Path, nil, "rev-parse", "HEAD")
	if !revisionResult.OK {
		return core.Ok(Capture{DurableRevision: workspace.DurableRevision, Changed: changed, Retained: true, Summary: core.Concat("capture revision failed: ", revisionResult.Error())})
	}
	revision := core.Trim(revisionResult.String())
	lease := core.Concat("--force-with-lease=refs/heads/", workspace.Branch, ":", workspace.DurableRevision)
	pushed := manager.gitOutput(captureContext, workspace.Path, environment,
		"push", lease, repository.CloneURL,
		core.Concat("HEAD:refs/heads/", workspace.Branch),
	)
	if !pushed.OK {
		manager.durable[workspace.RunID] = false
		return core.Ok(Capture{
			Revision:        revision,
			DurableRevision: workspace.DurableRevision,
			Changed:         changed,
			Retained:        true,
			Summary:         core.Concat("push failed; worktree retained: ", pushed.Error()),
		})
	}
	workspace.DurableRevision = revision
	manager.leases[workspace.RunID] = workspace
	refreshed := manager.refreshRunTracking(captureContext, workspace.Project, workspace.Branch, repository, environment, revision)
	if !refreshed.OK {
		manager.durable[workspace.RunID] = false
		return core.Ok(Capture{
			Revision:        revision,
			DurableRevision: revision,
			Changed:         changed,
			Retained:        true,
			Summary:         core.Concat("push succeeded but local tracking refresh failed; worktree retained: ", refreshed.Error()),
		})
	}
	manager.durable[workspace.RunID] = true
	summary := "workspace unchanged; branch pushed"
	if changed {
		summary = "run changes captured and pushed"
	}
	return core.Ok(Capture{Revision: revision, DurableRevision: revision, Changed: changed, Pushed: true, Summary: summary})
}

// ReconstructRun restores a missing worktree from its durable private branch.
func (manager *Manager) ReconstructRun(ctx context.Context, project work.Project, run work.Run) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace reconstruction context is required"))
	}
	if err := ctx.Err(); err != nil {
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "reconstruction context is done", err))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()

	validated := manager.validateRun(project, run, true)
	if !validated.OK {
		return validated
	}
	reconstructed := validated.Value.(RunWorkspace)
	if existing, exists := manager.leases[reconstructed.RunID]; exists {
		if manager.hasRecovery(reconstructed.RunID) {
			return core.Fail(core.Errorf("agent workspace run %s has retained provisional cleanup", reconstructed.RunID))
		}
		if existing.Path != reconstructed.Path || existing.Branch != reconstructed.Branch || existing.DurableRevision != reconstructed.DurableRevision {
			return core.Fail(core.NewError("agent workspace run lease differs from its durable record"))
		}
		return core.Ok(existing)
	}
	relativeResult := manager.internalRelative(reconstructed.Path)
	if !relativeResult.OK {
		return relativeResult
	}
	worktreeRelative := relativeResult.String()
	if manager.files.Exists(worktreeRelative) {
		branch := manager.gitOutput(ctx, reconstructed.Path, nil, "symbolic-ref", "--short", "HEAD")
		if !branch.OK || core.Trim(branch.String()) != reconstructed.Branch {
			return core.Fail(core.Errorf("agent workspace retained checkout is not on expected branch %s", reconstructed.Branch))
		}
		revision := manager.gitOutput(ctx, reconstructed.Path, nil, "rev-parse", "HEAD")
		if !revision.OK {
			return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to inspect retained checkout", revision.Err()))
		}
		reconstructed.BaseRevision = core.Trim(revision.String())
		if tracked := manager.recoverRunTracking(ctx, project, reconstructed.Branch, reconstructed.DurableRevision); !tracked.OK {
			return tracked
		}
		manager.leases[reconstructed.RunID] = reconstructed
		manager.durable[reconstructed.RunID] = false
		return core.Ok(reconstructed)
	}

	worktrees := manager.gitOutput(ctx, manager.root, nil, "--git-dir", project.ClonePath, "worktree", "list", "--porcelain")
	if !worktrees.OK {
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to inspect cached worktrees", worktrees.Err()))
	}
	if attachedPath := attachedBranchPath(worktrees.String(), reconstructed.Branch); attachedPath != "" {
		return core.Fail(core.Errorf("agent workspace branch %s is already attached to retained checkout %s", reconstructed.Branch, attachedPath))
	}

	if tracked := manager.recoverRunTracking(ctx, project, reconstructed.Branch, reconstructed.DurableRevision); !tracked.OK {
		return tracked
	}
	workspaceRunID := manager.runWorkspaceOwnerID(project.ID, reconstructed.Path)
	if workspaceRunID == "" {
		return core.Fail(core.NewError("agent workspace reconstructed worktree has no deterministic run owner"))
	}
	ownership := recoveryOwnership{
		receipt: RecoveryReceipt{
			Kind: "run", ProjectID: project.ID, WorkID: run.WorkID, RunID: run.ID,
			RunNumber: run.Number, WorkspaceRunID: workspaceRunID,
			Branch: reconstructed.Branch, Worktree: reconstructed.Path,
		},
		clone: project.ClonePath, relative: worktreeRelative, removeBranch: true,
	}
	manager.leases[reconstructed.RunID] = reconstructed
	manager.durable[reconstructed.RunID] = false
	manager.registerRecovery(ownership)
	remoteReference := core.Concat("refs/remotes/lem/", reconstructed.Branch)
	branched := manager.gitOutput(ctx, manager.root, nil,
		"--git-dir", project.ClonePath, "branch", "--force", reconstructed.Branch, remoteReference,
	)
	if !branched.OK {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.ReconstructRun", branched.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to restore local run branch", branched.Err()))
	}
	if ensureErr := manager.files.EnsureDir(core.PathDir(worktreeRelative)); ensureErr != nil {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.ReconstructRun", ensureErr.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to create reconstructed run directory", ensureErr))
	}
	added := manager.gitOutput(ctx, manager.root, nil,
		"--git-dir", project.ClonePath, "worktree", "add", reconstructed.Path, reconstructed.Branch,
	)
	if !added.OK {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.ReconstructRun", added.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to reconstruct run worktree", added.Err()))
	}
	revision := manager.gitOutput(ctx, reconstructed.Path, nil, "rev-parse", "HEAD")
	if !revision.OK {
		cleanup := manager.cleanupRecovery(ownership)
		if !cleanup.OK {
			return core.Fail(core.E("workspace.Manager.ReconstructRun", revision.Error(), cleanup.Err()))
		}
		return core.Fail(core.E("workspace.Manager.ReconstructRun", "failed to inspect reconstructed worktree", revision.Err()))
	}
	reconstructed.BaseRevision = core.Trim(revision.String())
	manager.leases[reconstructed.RunID] = reconstructed
	manager.clearRecoveryPath(reconstructed.Path)
	return core.Ok(reconstructed)
}

func (manager *Manager) refreshRunTracking(ctx context.Context, project work.Project, branch string, repository gitserver.Repository, environment []string, revision string) core.Result {
	remoteReference := core.Concat("refs/remotes/lem/", branch)
	updated := manager.gitOutput(ctx, manager.root, nil,
		"--git-dir", project.ClonePath, "update-ref", remoteReference, revision,
	)
	if !updated.OK {
		fetched := manager.gitOutput(ctx, manager.root, environment,
			"--git-dir", project.ClonePath, "fetch", "--no-tags", repository.CloneURL,
			core.Concat("+refs/heads/", branch, ":", remoteReference),
		)
		if !fetched.OK {
			return core.Fail(core.E("workspace.Manager.refreshRunTracking", updated.Error(), fetched.Err()))
		}
	}
	tracked := manager.gitOutput(ctx, manager.root, nil, "--git-dir", project.ClonePath, "rev-parse", remoteReference)
	if !tracked.OK {
		return core.Fail(core.E("workspace.Manager.refreshRunTracking", "failed to inspect local tracking reference", tracked.Err()))
	}
	if core.Trim(tracked.String()) != revision {
		return core.Fail(core.NewError("agent workspace local tracking reference differs from pushed run revision"))
	}
	return core.Ok(nil)
}

func (manager *Manager) recoverRunTracking(ctx context.Context, project work.Project, branch, durableRevision string) core.Result {
	remoteReference := core.Concat("refs/remotes/lem/", branch)
	trackedResult := manager.gitOutput(ctx, manager.root, nil,
		"--git-dir", project.ClonePath, "for-each-ref", "--format=%(objectname)", remoteReference,
	)
	if !trackedResult.OK {
		return core.Fail(core.E("workspace.Manager.recoverRunTracking", "failed to inspect local tracking reference", trackedResult.Err()))
	}
	trackedRevision := core.Trim(trackedResult.String())
	repositoryResult := manager.server.EnsureRepository(ctx, project.RepositoryName)
	if !repositoryResult.OK {
		return core.Fail(core.E("workspace.Manager.recoverRunTracking", "failed to resolve private repository", repositoryResult.Err()))
	}
	repository, ok := repositoryResult.Value.(gitserver.Repository)
	if !ok {
		return core.Fail(core.Errorf("agent workspace Git service returned %T instead of repository", repositoryResult.Value))
	}
	environmentResult := repositoryEnvironment(repository)
	if !environmentResult.OK {
		return environmentResult
	}
	remoteBranch := core.Concat("refs/heads/", branch)
	remoteResult := manager.gitOutput(ctx, manager.root, environmentResult.Value.([]string),
		"--git-dir", project.ClonePath, "ls-remote", "--heads", repository.CloneURL, remoteBranch,
	)
	if !remoteResult.OK {
		return core.Fail(core.E("workspace.Manager.recoverRunTracking", "failed to inspect durable run branch", remoteResult.Err()))
	}
	remoteRevision := ""
	remoteFields := core.Fields(remoteResult.String())
	if len(remoteFields) != 0 {
		if len(remoteFields) != 2 || remoteFields[1] != remoteBranch {
			return core.Fail(core.NewError("agent workspace private branch inspection returned an unexpected result"))
		}
		remoteRevision = remoteFields[0]
	}
	if remoteRevision != durableRevision {
		return core.Fail(core.NewError("agent workspace durable private branch differs from its acknowledged revision"))
	}
	if trackedRevision == durableRevision {
		return core.Ok(nil)
	}
	if durableRevision == "" {
		deleted := manager.gitOutput(ctx, manager.root, nil,
			"--git-dir", project.ClonePath, "update-ref", "-d", remoteReference,
		)
		if !deleted.OK {
			return core.Fail(core.E("workspace.Manager.recoverRunTracking", "failed to clear absent run tracking", deleted.Err()))
		}
		verified := manager.gitOutput(ctx, manager.root, nil,
			"--git-dir", project.ClonePath, "for-each-ref", "--format=%(objectname)", remoteReference,
		)
		if !verified.OK || core.Trim(verified.String()) != "" {
			return core.Fail(core.NewError("agent workspace local tracking reference differs from confirmed remote absence"))
		}
		return core.Ok(nil)
	}
	refreshed := manager.refreshRunTracking(ctx, project, branch, repository, environmentResult.Value.([]string), durableRevision)
	if !refreshed.OK {
		return core.Fail(core.E("workspace.Manager.recoverRunTracking", "failed to refresh acknowledged run tracking", refreshed.Err()))
	}
	return core.Ok(nil)
}

// ReleaseRun removes a clean worktree only after its branch is durably pushed.
func (manager *Manager) ReleaseRun(ctx context.Context, workspace RunWorkspace) core.Result {
	if manager == nil {
		return core.Fail(core.NewError("agent workspace manager is required"))
	}
	if ctx == nil {
		return core.Fail(core.NewError("agent workspace release context is required"))
	}
	if err := ctx.Err(); err != nil {
		return core.Fail(core.E("workspace.Manager.ReleaseRun", "release context is done", err))
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	leaseResult := manager.validLease(workspace)
	if !leaseResult.OK {
		return leaseResult
	}
	workspace = leaseResult.Value.(RunWorkspace)
	if !manager.durable[workspace.RunID] {
		return core.Fail(core.NewError("agent workspace worktree is not durably pushed and must be retained"))
	}
	status := manager.gitOutput(ctx, workspace.Path, nil, "status", "--porcelain=v1")
	if !status.OK || core.Trim(status.String()) != "" {
		return core.Fail(core.NewError("agent workspace worktree changed after capture and must be retained"))
	}
	removed := manager.gitOutput(ctx, manager.root, nil,
		"--git-dir", workspace.Project.ClonePath, "worktree", "remove", "--force", workspace.Path,
	)
	if !removed.OK {
		return core.Fail(core.E("workspace.Manager.ReleaseRun", "failed to remove isolated worktree", removed.Err()))
	}
	relativeResult := manager.internalRelative(workspace.Path)
	if !relativeResult.OK {
		return relativeResult
	}
	if _, statErr := manager.files.Stat(relativeResult.String()); statErr == nil {
		return core.Fail(core.NewError("agent workspace removed worktree path is still present"))
	} else if !core.Is(statErr, core.ErrNotExist) {
		return core.Fail(core.E("workspace.Manager.ReleaseRun", "failed to verify removed worktree path", statErr))
	}
	for runID, lease := range manager.leases {
		if lease.Path == workspace.Path {
			delete(manager.leases, runID)
			delete(manager.durable, runID)
		}
	}
	return core.Ok(nil)
}

func (manager *Manager) reviewSource(ctx context.Context, sourcePath string) core.Result {
	pathResult := canonicalDirectory(sourcePath)
	if !pathResult.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "invalid source directory", pathResult.Err()))
	}
	selectedPath := pathResult.String()
	rootResult := manager.probeRepositoryRoot(ctx, selectedPath)
	if !rootResult.OK {
		return rootResult
	}
	root := rootResult.String()
	if root == "" {
		includedResult := manager.adHocIncluded(ctx, selectedPath)
		if !includedResult.OK {
			return includedResult
		}
		included := includedResult.Value.([]string)
		hashResult := includedHash(selectedPath, included)
		if !hashResult.OK {
			return hashResult
		}
		identityName, identityEmail := manager.commitIdentity(ctx, selectedPath)
		return core.Ok(SourceReview{
			Path:           selectedPath,
			Root:           selectedPath,
			ProposedBranch: "main",
			CommitIdentity: core.Concat(identityName, " <", identityEmail, ">"),
			Git:            false,
			Clean:          true,
			Included:       included,
			IncludedHash:   hashResult.String(),
			identityName:   identityName,
			identityEmail:  identityEmail,
		})
	}
	rootCanonical := canonicalDirectory(root)
	if !rootCanonical.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "Git returned an invalid repository root", rootCanonical.Err()))
	}
	root = rootCanonical.String()
	branchResult := manager.gitOutput(ctx, root, nil, "symbolic-ref", "--short", "HEAD")
	branch := ""
	detached := !branchResult.OK
	if branchResult.OK {
		branch = core.Trim(branchResult.String())
	}
	revisionResult := manager.gitOutput(ctx, root, nil, "rev-parse", "HEAD")
	if !revisionResult.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to resolve source revision", revisionResult.Err()))
	}
	statusResult := manager.gitOutput(ctx, root, nil, "status", "--porcelain=v1")
	if !statusResult.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to inspect source status", statusResult.Err()))
	}
	includedResult := manager.gitOutput(ctx, root, nil, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
	if !includedResult.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to list source files", includedResult.Err()))
	}
	included := parseNULList(includedResult.String())
	hashResult := includedHash(root, included)
	if !hashResult.OK {
		return hashResult
	}
	identityName, identityEmail := manager.commitIdentity(ctx, root)
	proposedBranch := branch
	if proposedBranch == "" {
		proposedBranch = "main"
	}
	return core.Ok(SourceReview{
		Path:           selectedPath,
		Root:           root,
		Branch:         branch,
		ProposedBranch: proposedBranch,
		Revision:       core.Trim(revisionResult.String()),
		CommitIdentity: core.Concat(identityName, " <", identityEmail, ">"),
		Git:            true,
		Clean:          core.Trim(statusResult.String()) == "",
		Detached:       detached,
		Included:       included,
		IncludedHash:   hashResult.String(),
		identityName:   identityName,
		identityEmail:  identityEmail,
	})
}

func (manager *Manager) probeRepositoryRoot(ctx context.Context, selectedPath string) core.Result {
	runner, ok := manager.git.(detailedRunner)
	if !ok {
		root := manager.gitOutput(ctx, selectedPath, nil, "rev-parse", "--show-toplevel")
		if root.OK {
			return core.Ok(core.Trim(root.String()))
		}
		return core.Fail(core.E("workspace.Manager.ReviewSource", "Git runner cannot classify repository-root failure safely", root.Err()))
	}
	result := runner.RunDetailed(ctx, Command{
		Dir: selectedPath, Executable: "git", Args: []string{"rev-parse", "--show-toplevel"},
		Environment: []string{"LC_ALL=C"},
	})
	if !result.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to inspect repository root", result.Err()))
	}
	outcome, ok := result.Value.(CommandOutcome)
	if !ok {
		return core.Fail(core.Errorf("agent workspace Git root probe returned %T instead of command outcome", result.Value))
	}
	if outcome.ExitCode == 0 {
		root := core.Trim(outcome.Output)
		if root == "" {
			return core.Fail(core.NewError("agent workspace Git root probe returned an empty repository root"))
		}
		return core.Ok(root)
	}
	markerResult := repositoryMarkerExists(selectedPath)
	if !markerResult.OK {
		return markerResult
	}
	definiteNotRepository := outcome.ExitCode == 128 && core.Contains(core.Lower(outcome.Output), "not a git repository")
	if markerResult.Bool() || !definiteNotRepository {
		reason := "Git repository-root lookup failed ambiguously"
		if outcome.Failure != nil {
			reason = core.Concat(reason, ": ", outcome.Failure.Error())
		}
		return core.Fail(core.NewError(reason))
	}
	return core.Ok("")
}

func repositoryMarkerExists(selectedPath string) core.Result {
	path := selectedPath
	for {
		marker := core.Stat(core.PathJoin(path, ".git"))
		if marker.OK {
			return core.Ok(true)
		}
		if !core.IsNotExist(marker.Err()) {
			return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to inspect repository marker", marker.Err()))
		}
		parent := core.PathDir(path)
		if parent == path {
			return core.Ok(false)
		}
		path = parent
	}
}

func (manager *Manager) adHocIncluded(ctx context.Context, sourceRoot string) core.Result {
	reviewIDResult := pathSegment("review ID", manager.ids())
	if !reviewIDResult.OK {
		return reviewIDResult
	}
	reviewRelative := core.PathJoin(".reviews", core.Concat(reviewIDResult.String(), ".git"))
	if manager.files.Exists(reviewRelative) {
		if deleteErr := manager.files.DeleteAll(reviewRelative); deleteErr != nil {
			return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to clean stale review index", deleteErr))
		}
	}
	if ensureErr := manager.files.EnsureDir(".reviews"); ensureErr != nil {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to create review index directory", ensureErr))
	}
	reviewPathResult := manager.internalPath(".reviews", core.Concat(reviewIDResult.String(), ".git"))
	if !reviewPathResult.OK {
		return reviewPathResult
	}
	reviewPath := reviewPathResult.String()
	initialized := manager.gitOutput(ctx, manager.root, nil, "init", "--bare", "--quiet", reviewPath)
	if !initialized.OK {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to create temporary review index", initialized.Err()))
	}
	listed := manager.gitOutput(ctx, sourceRoot, nil,
		core.Concat("--git-dir=", reviewPath), core.Concat("--work-tree=", sourceRoot),
		"-c", "core.bare=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
	)
	deleteErr := manager.files.DeleteAll(reviewRelative)
	if !listed.OK {
		if deleteErr != nil {
			return core.Fail(core.E("workspace.Manager.ReviewSource", listed.Error(), deleteErr))
		}
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to list ad-hoc source files", listed.Err()))
	}
	if deleteErr != nil {
		return core.Fail(core.E("workspace.Manager.ReviewSource", "failed to remove temporary review index", deleteErr))
	}
	return core.Ok(parseNULList(listed.String()))
}

func (manager *Manager) initializeAdHoc(ctx context.Context, review SourceReview, projectID string) core.Result {
	initialized := manager.gitOutput(ctx, review.Root, nil, "init", "--initial-branch", review.ProposedBranch, ".")
	if !initialized.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to initialize ad-hoc Git repository", initialized.Err()))
	}
	if review.identityName == lemIdentityName && review.identityEmail == lemIdentityEmail {
		name := manager.gitOutput(ctx, review.Root, nil, "config", "--local", "user.name", lemIdentityName)
		if !name.OK {
			return core.Fail(core.E("workspace.Manager.Register", "failed to configure local LEM commit name", name.Err()))
		}
		email := manager.gitOutput(ctx, review.Root, nil, "config", "--local", "user.email", lemIdentityEmail)
		if !email.OK {
			return core.Fail(core.E("workspace.Manager.Register", "failed to configure local LEM commit email", email.Err()))
		}
	}
	staged := manager.gitOutput(ctx, review.Root, nil, "add", "--all")
	if !staged.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to stage ad-hoc baseline", staged.Err()))
	}
	committed := manager.gitOutput(ctx, review.Root, nil, "commit", "-m", core.Concat("LEM baseline for ", projectID))
	if !committed.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to commit ad-hoc baseline", committed.Err()))
	}
	return core.Ok(nil)
}

func (manager *Manager) configureCloneIdentity(ctx context.Context, clonePath, name, email string) core.Result {
	if core.Trim(name) == "" || core.Trim(email) == "" {
		return core.Fail(core.NewError("agent workspace clone commit identity is incomplete"))
	}
	configuredName := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "config", "user.name", name)
	if !configuredName.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to configure cached clone commit name", configuredName.Err()))
	}
	configuredEmail := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "config", "user.email", email)
	if !configuredEmail.OK {
		return core.Fail(core.E("workspace.Manager.Register", "failed to configure cached clone commit email", configuredEmail.Err()))
	}
	return core.Ok(nil)
}

func (manager *Manager) ensureCommitIdentity(ctx context.Context, directory string) core.Result {
	name := manager.gitOutput(ctx, directory, nil, "config", "--get", "user.name")
	email := manager.gitOutput(ctx, directory, nil, "config", "--get", "user.email")
	if name.OK && email.OK && core.Trim(name.String()) != "" && core.Trim(email.String()) != "" {
		return core.Ok(nil)
	}
	configuredName := manager.gitOutput(ctx, directory, nil, "config", "--local", "user.name", lemIdentityName)
	if !configuredName.OK {
		return configuredName
	}
	return manager.gitOutput(ctx, directory, nil, "config", "--local", "user.email", lemIdentityEmail)
}

func (manager *Manager) commitIdentity(ctx context.Context, directory string) (string, string) {
	nameResult := manager.gitOutput(ctx, directory, nil, "config", "--get", "user.name")
	emailResult := manager.gitOutput(ctx, directory, nil, "config", "--get", "user.email")
	if nameResult.OK && emailResult.OK {
		name := core.Trim(nameResult.String())
		email := core.Trim(emailResult.String())
		if name != "" && email != "" {
			return name, email
		}
	}
	return lemIdentityName, lemIdentityEmail
}

func (manager *Manager) validateRun(project work.Project, run work.Run, reconstruct bool) core.Result {
	projectIDResult := pathSegment("project ID", project.ID)
	if !projectIDResult.OK {
		return projectIDResult
	}
	runIDResult := pathSegment("run ID", run.ID)
	if !runIDResult.OK {
		return runIDResult
	}
	if run.ProjectID != project.ID {
		return core.Fail(core.NewError("agent workspace run project does not match the registered project"))
	}
	if core.Trim(project.RepositoryName) == "" || core.Trim(project.SourceBranch) == "" || core.Trim(project.SourceRevision) == "" {
		return core.Fail(core.NewError("agent workspace project requires repository, branch, and source revision"))
	}
	expectedCloneResult := manager.internalPath(project.ID, "repo.git")
	if !expectedCloneResult.OK {
		return expectedCloneResult
	}
	if project.ClonePath != expectedCloneResult.String() {
		return core.Fail(core.NewError("agent workspace cached clone is outside the configured internal root"))
	}
	durableRevision := core.Trim(run.DurableRevision)
	if !reconstruct && durableRevision != "" {
		return core.Fail(core.NewError("agent workspace root run cannot start with a private durable revision"))
	}
	branchResult := runBranch(run.WorkID, run.Number)
	if !branchResult.OK {
		return branchResult
	}
	branch := branchResult.String()
	if reconstruct && core.Trim(run.Branch) != "" {
		branch = core.Trim(run.Branch)
		if !core.HasPrefix(branch, "lem/work/") || core.Contains(branch, "..") || core.Contains(branch, " ") {
			return core.Fail(core.NewError("agent workspace durable branch is invalid"))
		}
	} else if core.Trim(run.Branch) != "" && core.Trim(run.Branch) != branch {
		return core.Fail(core.NewError("agent workspace run branch differs from its deterministic branch"))
	}
	pathResult := manager.internalPath(project.ID, "runs", run.ID, "worktree")
	if !pathResult.OK {
		return pathResult
	}
	path := pathResult.String()
	if reconstruct && core.Trim(run.Worktree) != "" {
		pathResult = manager.internalAbsolute(run.Worktree)
		if !pathResult.OK {
			return pathResult
		}
		path = pathResult.String()
	} else if core.Trim(run.Worktree) != "" && run.Worktree != path {
		return core.Fail(core.NewError("agent workspace run path differs from its deterministic internal path"))
	}
	return core.Ok(RunWorkspace{
		Project:         project,
		RunID:           run.ID,
		Branch:          branch,
		Path:            path,
		BaseRevision:    project.SourceRevision,
		DurableRevision: durableRevision,
	})
}

func (manager *Manager) validLease(workspace RunWorkspace) core.Result {
	runIDResult := pathSegment("run ID", workspace.RunID)
	if !runIDResult.OK {
		return runIDResult
	}
	lease, exists := manager.leases[workspace.RunID]
	if !exists {
		return core.Fail(core.Errorf("agent workspace run %s has no active worktree lease", workspace.RunID))
	}
	if manager.hasRecoveryKind(workspace.RunID, "run") {
		return core.Fail(core.Errorf("agent workspace run %s has retained provisional cleanup", workspace.RunID))
	}
	if lease.Path != workspace.Path || lease.Branch != workspace.Branch || lease.Project.ID != workspace.Project.ID {
		return core.Fail(core.NewError("agent workspace supplied lease differs from the active worktree"))
	}
	if contained := manager.internalAbsolute(lease.Path); !contained.OK {
		return contained
	}
	return core.Ok(lease)
}

func (manager *Manager) cleanupFailedWorktree(ctx context.Context, clonePath, worktreePath, worktreeRelative, branch string, removeBranch bool) core.Result {
	failures := make([]string, 0, 8)
	initialWorktrees := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "worktree", "list", "--porcelain")
	if !initialWorktrees.OK {
		return core.Fail(core.E("workspace.cleanupFailedWorktree", core.Concat("recovery worktree ", worktreePath, ": worktree inspect: ", initialWorktrees.Error()), nil))
	}
	attachedBranch, attached := worktreeBranchAtPath(initialWorktrees.String(), worktreePath)
	if attached && core.Trim(branch) != "" && attachedBranch != branch {
		return core.Fail(core.E("workspace.cleanupFailedWorktree", core.Concat("recovery worktree ", worktreePath, ": attached branch differs from retained ownership"), nil))
	}
	if attached {
		removed := manager.gitOutput(ctx, manager.root, nil,
			"--git-dir", clonePath, "worktree", "remove", "--force", worktreePath,
		)
		if !removed.OK {
			failures = append(failures, core.Concat("worktree remove: ", removed.Error()))
		}
	}
	pruned := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "worktree", "prune")
	if !pruned.OK {
		failures = append(failures, core.Concat("worktree prune: ", pruned.Error()))
	}
	if removeBranch && core.Trim(branch) != "" {
		listed := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "branch", "--list", branch)
		if !listed.OK {
			failures = append(failures, core.Concat("branch inspect: ", listed.Error()))
		} else if core.Trim(listed.String()) != "" {
			deleted := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "branch", "--delete", "--force", branch)
			if !deleted.OK {
				failures = append(failures, core.Concat("branch remove: ", deleted.Error()))
			}
		}
	}
	verified := true
	worktrees := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "worktree", "list", "--porcelain")
	if !worktrees.OK {
		verified = false
		failures = append(failures, core.Concat("worktree verify: ", worktrees.Error()))
	} else if _, retained := worktreeBranchAtPath(worktrees.String(), worktreePath); retained {
		verified = false
		failures = append(failures, "worktree verify: retained Git worktree metadata")
	}
	if removeBranch && core.Trim(branch) != "" {
		listed := manager.gitOutput(ctx, manager.root, nil, "--git-dir", clonePath, "branch", "--list", branch)
		if !listed.OK {
			verified = false
			failures = append(failures, core.Concat("branch verify: ", listed.Error()))
		} else if core.Trim(listed.String()) != "" {
			verified = false
			failures = append(failures, "branch verify: generated branch remains")
		}
	}
	if _, statErr := manager.files.Stat(worktreeRelative); statErr == nil {
		verified = false
		// Report what Git believes alongside the directory that survived.
		// When these disagree the cause is a path the listing spells
		// differently from the one we looked for — separator, casing, a
		// short 8.3 name — and without both sides the failure is
		// indistinguishable from the OS refusing to unlink a file in use.
		failures = append(failures, core.Concat(
			"filesystem verify: retained worktree directory; git lists: ",
			worktreeListingPaths(worktrees.String())))
	} else if !core.Is(statErr, core.ErrNotExist) {
		verified = false
		failures = append(failures, core.Concat("filesystem verify: ", statErr.Error()))
	}
	if !verified {
		return core.Fail(core.E("workspace.cleanupFailedWorktree", core.Concat("recovery worktree ", worktreePath, ": ", core.Join("; ", failures...)), nil))
	}
	for runID, lease := range manager.leases {
		if lease.Path == worktreePath {
			delete(manager.leases, runID)
			delete(manager.durable, runID)
		}
	}
	delete(manager.reviews, worktreePath)
	manager.clearRecoveryPath(worktreePath)
	return core.Ok(nil)
}

// worktreeBranchAtPath reports the branch checked out in the worktree at path,
// reading `git worktree list --porcelain` output, and whether that worktree is
// listed at all.
//
// Paths are compared in slash form. Git prints worktree paths with forward
// slashes on EVERY platform, so the byte comparison this used to do never
// matched a filepath-built Windows path ("C:\...\worktree"). The consequences
// ran the whole way through cleanupFailedWorktree: it read the answer as "not
// a worktree", skipped `worktree remove` entirely, and left the directory on
// disk with its branch still checked out — which is in turn why
// `branch --delete --force` exited 1. The verify step calls this same helper,
// so it agreed the metadata was gone, and the only symptom that reached the
// surface was a retained directory that looked for all the world like a
// Windows file lock.
func worktreeBranchAtPath(output, path string) (string, bool) {
	want := comparableWorktreePath(path)
	found := false
	for _, line := range core.Split(output, "\n") {
		line = core.Trim(line)
		if found && line == "" {
			return "", true
		}
		if core.HasPrefix(line, "worktree ") {
			if found {
				return "", true
			}
			found = comparableWorktreePath(core.TrimPrefix(line, "worktree ")) == want
			continue
		}
		if found && core.HasPrefix(line, "branch refs/heads/") {
			return core.TrimPrefix(line, "branch refs/heads/"), true
		}
	}
	return "", found
}

// worktreeListingPaths extracts just the "worktree <path>" entries from a
// porcelain listing, joined for a one-line diagnostic. The rest of the
// porcelain output (HEAD revisions, branch refs) says nothing about why a
// path failed to match.
func worktreeListingPaths(output string) string {
	paths := make([]string, 0, 4)
	for _, line := range core.Split(output, "\n") {
		if line = core.Trim(line); core.HasPrefix(line, "worktree ") {
			paths = append(paths, core.TrimPrefix(line, "worktree "))
		}
	}
	if len(paths) == 0 {
		return "(no worktrees listed)"
	}
	return core.Join(", ", paths...)
}

// comparableWorktreePath renders a path in the form worktree listings are
// matched on: forward slashes throughout, lower-cased only where the
// platform's own filenames are case-insensitive. Folding on POSIX would
// wrongly equate two directories that genuinely differ.
func comparableWorktreePath(path string) string {
	slashed := core.PathToSlash(path)
	if string(core.PathSeparator) == `\` {
		return core.Lower(slashed)
	}
	return slashed
}

func (manager *Manager) runWorkspaceOwnerID(projectID, worktreePath string) string {
	relative := manager.internalRelative(worktreePath)
	if !relative.OK {
		return ""
	}
	parts := core.Split(core.PathToSlash(relative.String()), "/")
	if len(parts) != 4 || parts[0] != projectID || parts[1] != "runs" || parts[3] != "worktree" {
		return ""
	}
	if validated := pathSegment("workspace run ID", parts[2]); !validated.OK {
		return ""
	}
	return parts[2]
}

func (manager *Manager) cleanupRecovery(ownership recoveryOwnership) core.Result {
	cleanupContext, cancelCleanup := context.WithTimeout(context.Background(), manager.cleanupTimeout)
	defer cancelCleanup()
	return manager.cleanupFailedWorktree(cleanupContext, ownership.clone, ownership.receipt.Worktree, ownership.relative, ownership.receipt.Branch, ownership.removeBranch)
}

func (manager *Manager) gitOutput(ctx context.Context, directory string, environment []string, arguments ...string) core.Result {
	result := manager.git.Run(ctx, Command{
		Dir:         directory,
		Executable:  "git",
		Args:        append([]string(nil), arguments...),
		Environment: append([]string(nil), environment...),
	})
	if !result.OK {
		return core.Fail(core.E("workspace.git", core.Concat("git ", core.Join(" ", arguments...)), result.Err()))
	}
	output, ok := result.Value.(string)
	if !ok {
		return core.Fail(core.Errorf("agent workspace Git runner returned %T instead of string output", result.Value))
	}
	return core.Ok(output)
}

func (manager *Manager) internalPath(segments ...string) core.Result {
	return manager.internalAbsolute(core.PathJoin(append([]string{manager.root}, segments...)...))
}

func (manager *Manager) internalAbsolute(path string) core.Result {
	if !core.PathIsAbs(path) {
		return core.Fail(core.NewError("agent workspace internal path must be absolute"))
	}
	absResult := core.PathAbs(path)
	if !absResult.OK {
		return core.Fail(core.E("workspace.internalAbsolute", "failed to normalize internal path", absResult.Err()))
	}
	abs := absResult.String()
	relativeResult := core.PathRel(manager.root, abs)
	if !relativeResult.OK {
		return core.Fail(core.E("workspace.internalAbsolute", "failed to compare internal path", relativeResult.Err()))
	}
	relative := relativeResult.String()
	if relative == ".." || core.HasPrefix(relative, "../") || core.HasPrefix(relative, `..\`) || core.PathIsAbs(relative) {
		return core.Fail(core.NewError("agent workspace path escapes the configured internal root"))
	}
	return core.Ok(abs)
}

func (manager *Manager) internalRelative(path string) core.Result {
	absResult := manager.internalAbsolute(path)
	if !absResult.OK {
		return absResult
	}
	relativeResult := core.PathRel(manager.root, absResult.String())
	if !relativeResult.OK {
		return relativeResult
	}
	return core.Ok(relativeResult.String())
}

func canonicalDirectory(configured string) core.Result {
	configured = core.Trim(configured)
	if configured == "" {
		return core.Fail(core.NewError("directory path is required"))
	}
	absResult := core.PathAbs(configured)
	if !absResult.OK {
		return core.Fail(core.E("workspace.canonicalDirectory", "failed to resolve absolute path", absResult.Err()))
	}
	evaluated := core.PathEvalSymlinks(absResult.String())
	if !evaluated.OK {
		return core.Fail(core.E("workspace.canonicalDirectory", "failed to resolve directory symlinks", evaluated.Err()))
	}
	path := evaluated.String()
	stat := core.Stat(path)
	if !stat.OK {
		return core.Fail(core.E("workspace.canonicalDirectory", "failed to inspect directory", stat.Err()))
	}
	info, ok := stat.Value.(interface{ IsDir() bool })
	if !ok || !info.IsDir() {
		return core.Fail(core.NewError("configured path is not a directory"))
	}
	return core.Ok(path)
}

func pathSegment(label, configured string) core.Result {
	value := core.Trim(configured)
	if value == "" || value == "." || value == ".." || core.Contains(value, "/") || core.Contains(value, `\`) || core.Contains(value, "\x00") {
		return core.Fail(core.Errorf("agent workspace %s must be one safe path segment", label))
	}
	return core.Ok(value)
}

func runBranch(workID string, number int) core.Result {
	if number <= 0 {
		return core.Fail(core.NewError("agent workspace run number must be positive"))
	}
	component := branchComponent(workID)
	if component == "" {
		return core.Fail(core.NewError("agent workspace work ID cannot form a Git branch"))
	}
	return core.Ok(core.Concat("lem/work/", component, "/run-", core.Itoa(number)))
}

func branchComponent(configured string) string {
	input := []byte(core.Trim(configured))
	output := make([]byte, 0, len(input))
	separator := false
	for _, character := range input {
		allowed := character >= 'a' && character <= 'z' || character >= 'A' && character <= 'Z' || character >= '0' && character <= '9' || character == '_' || character == '.' || character == '-'
		if allowed {
			output = append(output, character)
			separator = false
			continue
		}
		if len(output) > 0 && !separator {
			output = append(output, '-')
			separator = true
		}
	}
	for len(output) > 0 && (output[0] == '.' || output[0] == '-') {
		output = output[1:]
	}
	for len(output) > 0 && (output[len(output)-1] == '.' || output[len(output)-1] == '-') {
		output = output[:len(output)-1]
	}
	return string(output)
}

func parseNULList(output string) []string {
	parts := core.Split(output, "\x00")
	files := make([]string, 0, len(parts))
	for _, part := range parts {
		part = core.Trim(part)
		if part != "" {
			files = append(files, part)
		}
	}
	core.SliceSort(files)
	return files
}

func includedHash(root string, included []string) core.Result {
	medium, mediumErr := coreio.NewSandboxed(root)
	if mediumErr != nil {
		return core.Fail(core.E("workspace.includedHash", "failed to open reviewed source medium", mediumErr))
	}
	// The medium holds an os.Root, an open handle on root: leaked, it pinned
	// the reviewed tree until GC, and Windows won't remove a directory while
	// any handle on it is open.
	if closer, ok := medium.(interface{ Close() error }); ok {
		defer closer.Close()
	}
	entries := make([]string, 0, len(included))
	for _, path := range included {
		if path == "" || core.PathIsAbs(path) || path == ".." || core.HasPrefix(path, "../") || core.HasPrefix(path, `..\`) {
			return core.Fail(core.Errorf("agent workspace included path is unsafe: %q", path))
		}
		content, readErr := medium.Read(path)
		if readErr != nil {
			return core.Fail(core.E("workspace.includedHash", core.Concat("failed to read included source ", path), readErr))
		}
		entries = append(entries, core.Concat(core.Itoa(len(path)), ":", path, ":", core.SHA256HexString(content)))
	}
	return core.Ok(core.SHA256HexString(core.Join("\n", entries...)))
}

func repositoryEnvironment(repository gitserver.Repository) core.Result {
	identity := core.Trim(repository.IdentityFile)
	knownHosts := core.Trim(repository.KnownHostsFile)
	if identity == "" && knownHosts == "" {
		return core.Ok([]string(nil))
	}
	if identity == "" || knownHosts == "" || !core.PathIsAbs(identity) || !core.PathIsAbs(knownHosts) {
		return core.Fail(core.NewError("agent workspace private Git requires absolute identity and known-host paths"))
	}
	sshCommand := core.Concat(
		"ssh -i ", shellQuote(identity),
		" -o IdentitiesOnly=yes",
		" -o UserKnownHostsFile=", shellQuote(knownHosts),
		" -o StrictHostKeyChecking=yes",
	)
	return core.Ok([]string{core.Concat("GIT_SSH_COMMAND=", sshCommand)})
}

func shellQuote(value string) string {
	return core.Concat("'", core.Replace(value, "'", `'"'"'`), "'")
}

func attachedBranchPath(output, branch string) string {
	worktreePath := ""
	for _, line := range core.Split(output, "\n") {
		if core.HasPrefix(line, "worktree ") {
			worktreePath = core.TrimPrefix(line, "worktree ")
			continue
		}
		if line == core.Concat("branch refs/heads/", branch) {
			return worktreePath
		}
	}
	return ""
}
