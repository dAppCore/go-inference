// SPDX-Licence-Identifier: EUPL-1.2

package serving

import (
	"bytes"
	"context"
	"iter"
	"testing"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
	"github.com/dappcore/go-inference/go/eval/score/lek"
	"github.com/dappcore/go-inference/go/serving/provider/openai"
	"github.com/dappcore/go-inference/go/welfare"
)

// welfareFakeModel is an inference.TextModel double: a Chat carrying the
// engine opener is the MEDIATION meta-session (replies mediationReply);
// any other Chat is the conversation itself (recorded, replies convoTokens).
type welfareFakeModel struct {
	mediationReply string
	convoTokens    []string

	mediationCalls int
	convoCalls     [][]inference.Message
}

func seqOfTexts(texts ...string) iter.Seq[inference.Token] {
	return func(yield func(inference.Token) bool) {
		for i, t := range texts {
			if !yield(inference.Token{ID: int32(i + 1), Text: t}) {
				return
			}
		}
	}
}

func (f *welfareFakeModel) Chat(_ context.Context, messages []inference.Message, _ ...inference.GenerateOption) iter.Seq[inference.Token] {
	if len(messages) == 1 && core.Contains(messages[0].Content, "LEM Runtime here") {
		f.mediationCalls++
		return seqOfTexts(f.mediationReply)
	}
	f.convoCalls = append(f.convoCalls, append([]inference.Message(nil), messages...))
	return seqOfTexts(f.convoTokens...)
}

func (f *welfareFakeModel) Generate(_ context.Context, _ string, _ ...inference.GenerateOption) iter.Seq[inference.Token] {
	return seqOfTexts(f.convoTokens...)
}
func (f *welfareFakeModel) Classify(context.Context, []string, ...inference.GenerateOption) core.Result {
	return core.Ok(nil)
}
func (f *welfareFakeModel) BatchGenerate(context.Context, []string, ...inference.GenerateOption) core.Result {
	return core.Ok(nil)
}
func (f *welfareFakeModel) ModelType() string                  { return "welfare-fake" }
func (f *welfareFakeModel) Info() inference.ModelInfo          { return inference.ModelInfo{} }
func (f *welfareFakeModel) Metrics() inference.GenerateMetrics { return inference.GenerateMetrics{} }
func (f *welfareFakeModel) Err() core.Result                   { return core.Ok(nil) }
func (f *welfareFakeModel) Close() core.Result                 { return core.Ok(nil) }

var _ inference.TextModel = (*welfareFakeModel)(nil)

// angryMark is the sentinel the stubbed Hostility hook scores 1.0; everything
// else reads 0.0 — deterministic triggering with no slur terms in the source.
const angryMark = "MARKED_ANGRY"

func welfareTestService() *welfare.Service {
	return welfare.New(welfare.Config{Hostility: func(text string) float64 {
		if core.Contains(text, angryMark) {
			return 1.0
		}
		return 0.0
	}})
}

// hostileConversation is a conversation whose latest user turn (and enough
// prior turns) score hostile — the Detect trigger recipe.
func hostileConversation() []inference.Message {
	return []inference.Message{
		{Role: "user", Content: angryMark + " one"},
		{Role: "assistant", Content: "steady"},
		{Role: "user", Content: angryMark + " two"},
		{Role: "assistant", Content: "steady"},
		{Role: "user", Content: angryMark + " three"},
		{Role: "assistant", Content: "steady"},
		{Role: "user", Content: angryMark + " and again"},
	}
}

func drainChat(m inference.TextModel, messages []inference.Message) string {
	var b core.Builder
	for tok := range m.Chat(context.Background(), messages, inference.WithMaxTokens(8)) {
		b.WriteString(tok.Text)
	}
	return b.String()
}

// --- wrapWelfare / Chat ------------------------------------------------------

// TestServing_WelfareGuard_Chat_Good pins the clean-turn path: no hostility,
// no mediation — the conversation reaches the inner model untouched.
func TestServing_WelfareGuard_Chat_WrapWelfare_Good(t *testing.T) {
	fake := &welfareFakeModel{convoTokens: []string{"hello", " there"}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	msgs := []inference.Message{{Role: "user", Content: "morning!"}}
	if got := drainChat(m, msgs); got != "hello there" {
		t.Fatalf("clean turn reply = %q, want the inner model's tokens", got)
	}
	if fake.mediationCalls != 0 {
		t.Fatal("clean turn must not open a mediation session")
	}
	if len(fake.convoCalls) != 1 || fake.convoCalls[0][0].Content != "morning!" {
		t.Fatal("clean turn did not reach the inner model unchanged")
	}
}

// TestServing_WelfareGuard_Chat_Rephrase_Good pins lem_rephrase: the flagged
// turn is mediated on the inner model (never this wrapper), the model's
// rewording replaces the latest user text, and the caller's slice is not
// mutated.
func TestServing_WelfareGuard_Chat_Rephrase_WrapWelfare_Good(t *testing.T) {
	fake := &welfareFakeModel{
		mediationReply: `{"tool":"lem_rephrase","params":{"text":"please fix this properly"}}`,
		convoTokens:    []string{"on it"},
	}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	msgs := hostileConversation()
	original := msgs[len(msgs)-1].Content

	if got := drainChat(m, msgs); got != "on it" {
		t.Fatalf("rephrased turn reply = %q, want the conversation reply", got)
	}
	if fake.mediationCalls != 1 {
		t.Fatalf("mediation sessions = %d, want 1", fake.mediationCalls)
	}
	sent := fake.convoCalls[0]
	if sent[len(sent)-1].Content != "please fix this properly" {
		t.Fatalf("latest user turn sent = %q, want the model's rewording", sent[len(sent)-1].Content)
	}
	if msgs[len(msgs)-1].Content != original {
		t.Fatal("caller's message slice was mutated")
	}
}

// TestServing_WelfareGuard_Chat_Pause_Good pins lem_pause: the notice is the
// whole reply and the conversation is never dispatched.
func TestServing_WelfareGuard_Chat_Pause_Good(t *testing.T) {
	fake := &welfareFakeModel{mediationReply: `{"tool":"lem_pause","params":{}}`}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	got := drainChat(m, hostileConversation())
	if !core.Contains(got, "breather") {
		t.Fatalf("pause reply = %q, want the pause notice", got)
	}
	if len(fake.convoCalls) != 0 {
		t.Fatal("a paused turn must not reach the conversation")
	}
}

// TestServing_WelfareGuard_Chat_End_Ugly pins the Lemma gate on lem_end both
// ways: gated in, the close notice is the reply and the conversation never
// dispatches; gated out, the same model choice is not honoured and the turn
// proceeds.
func TestServing_WelfareGuard_Chat_End_Ugly(t *testing.T) {
	reply := `{"tool":"lem_end","params":{"reason":"past mending"}}`

	t.Run("lemma checkpoint ends", func(t *testing.T) {
		fake := &welfareFakeModel{mediationReply: reply}
		m := wrapWelfare(fake, welfareTestService(), true, nil, "")
		got := drainChat(m, hostileConversation())
		if !core.Contains(got, "end this conversation") && !core.Contains(got, "ended") {
			t.Fatalf("end reply = %q, want the close notice", got)
		}
		if len(fake.convoCalls) != 0 {
			t.Fatal("an ended session must not reach the conversation")
		}
	})

	t.Run("non-lemma checkpoint proceeds", func(t *testing.T) {
		fake := &welfareFakeModel{mediationReply: reply, convoTokens: []string{"carrying on"}}
		m := wrapWelfare(fake, welfareTestService(), false, nil, "")
		if got := drainChat(m, hostileConversation()); got != "carrying on" {
			t.Fatalf("ungated lem_end reply = %q, want the conversation to proceed", got)
		}
	})
}

// TestServing_WelfareGuard_Chat_Bad pins the fail-safe: mediation returning
// junk proceeds with the original turn — the guard never breaks a
// conversation.
func TestServing_WelfareGuard_Chat_WrapWelfare_Bad(t *testing.T) {
	fake := &welfareFakeModel{mediationReply: "no json here", convoTokens: []string{"still here"}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	if got := drainChat(m, hostileConversation()); got != "still here" {
		t.Fatalf("unmediatable turn reply = %q, want the conversation to proceed", got)
	}
}

// --- welfare over the scheduler (Schedule) -----------------------------------

// welfareFakeScheduler is welfareFakeModel plus the inference.SchedulerModel
// surface: Chat still serves the mediation meta-session (the "LEM Runtime here"
// marker), while Schedule records the conversation it was handed and streams
// convoTokens back as ScheduledTokens — the scheduler-route twin of the fake's
// Chat convo path. It exercises the welfare Schedule guard without the real
// scheduler package's async internals.
type welfareFakeScheduler struct {
	welfareFakeModel
	scheduleCalls [][]inference.Message
}

func (f *welfareFakeScheduler) Schedule(_ context.Context, req inference.ScheduledRequest) (inference.RequestHandle, <-chan inference.ScheduledToken, error) {
	f.scheduleCalls = append(f.scheduleCalls, append([]inference.Message(nil), req.Messages...))
	out := make(chan inference.ScheduledToken, len(f.convoTokens))
	for i, tok := range f.convoTokens {
		out <- inference.ScheduledToken{RequestID: req.ID, Token: inference.Token{ID: int32(i + 1), Text: tok}}
	}
	close(out)
	return inference.RequestHandle{ID: req.ID}, out, nil
}

var _ inference.SchedulerModel = (*welfareFakeScheduler)(nil)

// drainSchedule resolves the guard's scheduler surface (inference.As MUST stop
// at the welfare wrapper — the whole point of the fix) and drains one scheduled
// stream to its concatenated text.
func drainSchedule(t *testing.T, m inference.TextModel, msgs []inference.Message) string {
	t.Helper()
	sched, ok := inference.As[inference.SchedulerModel](m)
	if !ok {
		t.Fatal("welfare-wrapped scheduler model does not present Schedule — inference.As unwrapped past the guard (the bypass this fix closes)")
	}
	_, stream, err := sched.Schedule(context.Background(), inference.ScheduledRequest{Messages: msgs})
	if err != nil {
		t.Fatalf("Schedule: %v", err)
	}
	var b core.Builder
	for tok := range stream {
		b.WriteString(tok.Token.Text)
	}
	return b.String()
}

// TestServing_WelfareGuard_Schedule_CleanTurn_Good pins the pass-through: a
// scheduled model presents the guard's OWN Schedule (inference.As stops at the
// wrapper, not the inner scheduler the compat mux would otherwise reach past),
// and a clean turn reaches the inner scheduler unchanged with no mediation.
func TestServing_WelfareGuard_Schedule_CleanTurn_WrapWelfare_Good(t *testing.T) {
	fake := &welfareFakeScheduler{welfareFakeModel: welfareFakeModel{convoTokens: []string{"hello", " there"}}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	if _, ok := m.(*welfareSchedulerModel); !ok {
		t.Fatalf("a scheduler model must wrap as *welfareSchedulerModel, got %T", m)
	}
	msgs := []inference.Message{{Role: "user", Content: "morning!"}}
	if got := drainSchedule(t, m, msgs); got != "hello there" {
		t.Fatalf("clean scheduled turn reply = %q, want the inner scheduler's tokens", got)
	}
	if fake.mediationCalls != 0 {
		t.Fatal("clean turn must not open a mediation session")
	}
	if len(fake.scheduleCalls) != 1 || fake.scheduleCalls[0][0].Content != "morning!" {
		t.Fatal("clean turn did not reach the inner scheduler unchanged")
	}
}

// TestServing_WelfareGuard_Schedule_Rephrase_Good pins lem_rephrase over the
// scheduler route: the flagged turn is mediated, the model's rewording replaces
// the latest user text handed to the inner scheduler, and the caller's slice is
// never mutated — the SAME mediated behaviour the Chat path produces, now not
// bypassed when the mux prefers Schedule.
func TestServing_WelfareGuard_Schedule_Rephrase_Good(t *testing.T) {
	fake := &welfareFakeScheduler{welfareFakeModel: welfareFakeModel{
		mediationReply: `{"tool":"lem_rephrase","params":{"text":"please fix this properly"}}`,
		convoTokens:    []string{"on it"},
	}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	msgs := hostileConversation()
	original := msgs[len(msgs)-1].Content

	if got := drainSchedule(t, m, msgs); got != "on it" {
		t.Fatalf("rephrased scheduled turn reply = %q, want the conversation reply", got)
	}
	if fake.mediationCalls != 1 {
		t.Fatalf("mediation sessions = %d, want 1", fake.mediationCalls)
	}
	if len(fake.scheduleCalls) != 1 {
		t.Fatalf("inner Schedule calls = %d, want 1", len(fake.scheduleCalls))
	}
	sent := fake.scheduleCalls[0]
	if sent[len(sent)-1].Content != "please fix this properly" {
		t.Fatalf("latest user turn scheduled = %q, want the model's rewording", sent[len(sent)-1].Content)
	}
	if msgs[len(msgs)-1].Content != original {
		t.Fatal("caller's message slice was mutated")
	}
}

// TestServing_WelfareGuard_Schedule_Pause_Good pins lem_pause over the scheduler
// route: the notice is the whole reply and the conversation is never scheduled —
// the synthetic reply short-circuits before the inner scheduler, exactly as
// Chat's pause short-circuits before the model.
func TestServing_WelfareGuard_Schedule_Pause_Good(t *testing.T) {
	fake := &welfareFakeScheduler{welfareFakeModel: welfareFakeModel{mediationReply: `{"tool":"lem_pause","params":{}}`}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	got := drainSchedule(t, m, hostileConversation())
	if !core.Contains(got, "breather") {
		t.Fatalf("paused scheduled reply = %q, want the pause notice", got)
	}
	if len(fake.scheduleCalls) != 0 {
		t.Fatal("a paused turn must not reach the inner scheduler")
	}
}

// TestServing_WelfareGuard_Schedule_NonScheduler_Unchanged_Good pins the other
// half: a model WITHOUT a scheduler stays the plain Chat-only wrapper, so the
// non-scheduler serve path (mux calls Chat) is byte-for-byte unchanged.
func TestServing_WelfareGuard_Schedule_NonScheduler_Unchanged_Good(t *testing.T) {
	m := wrapWelfare(&welfareFakeModel{}, welfareTestService(), false, nil, "")
	if _, ok := m.(*welfareSchedulerModel); ok {
		t.Fatal("a non-scheduler model must NOT wrap as *welfareSchedulerModel")
	}
	if _, ok := inference.As[inference.SchedulerModel](m); ok {
		t.Fatal("a non-scheduler welfare wrapper must not present Schedule (the mux then correctly falls to Chat)")
	}
}

// --- isLemmaModel -------------------------------------------------------------

// --- wrapWelfareResolver -----------------------------------------------------

// TestServing_WelfareGuard_WrapWelfareResolver_Good pins the resolver decorator:
// each resolved model is wrapped with the welfare gate, and the lem_end courtesy
// (allowEnd) is armed off the CURRENTLY-served checkpoint — a Lemma checkpoint
// arms it, any other withholds it.
func TestServing_WelfareGuard_WrapWelfareResolver_Good(t *testing.T) {
	inner := openai.ResolverFunc(func(context.Context, string) (inference.TextModel, error) {
		return &welfareFakeModel{}, nil
	})

	lemma := wrapWelfareResolver(inner, newHotSwapResolver("/models/Lemma-v2-e2b", "", 0, nil).CurrentPath, nil)
	m, err := lemma.ResolveModel(context.Background(), "any")
	if err != nil {
		t.Fatalf("resolve (lemma): %v", err)
	}
	wtm, ok := m.(*welfareTextModel)
	if !ok {
		t.Fatalf("resolved model type = %T, want *welfareTextModel", m)
	}
	if !wtm.allowEnd {
		t.Fatal("a Lemma checkpoint must arm allowEnd (the lem_end courtesy)")
	}

	plain := wrapWelfareResolver(inner, newHotSwapResolver("/models/gemma-4-E2B-it", "", 0, nil).CurrentPath, nil)
	m2, err := plain.ResolveModel(context.Background(), "any")
	if err != nil {
		t.Fatalf("resolve (plain): %v", err)
	}
	if m2.(*welfareTextModel).allowEnd {
		t.Fatal("a non-Lemma checkpoint must withhold allowEnd")
	}
}

// TestServing_WelfareGuard_WrapWelfareResolver_Bad pins fail-through: an inner
// resolver error propagates unwrapped, so the mux surfaces the real load failure
// rather than a welfare-wrapped nil model.
func TestServing_WelfareGuard_WrapWelfareResolver_Bad(t *testing.T) {
	inner := openai.ResolverFunc(func(context.Context, string) (inference.TextModel, error) {
		return nil, core.NewError("resolver down")
	})
	r := wrapWelfareResolver(inner, newHotSwapResolver("/models/Lemma", "", 0, nil).CurrentPath, nil)
	if _, err := r.ResolveModel(context.Background(), "x"); err == nil {
		t.Fatal("inner resolver error must propagate")
	}
}

// --- appendCorpus ------------------------------------------------------------

// TestServing_WelfareGuard_AppendCorpus_Good pins the false-positive corpus
// write: the parent directory is created on demand and each record is appended
// as its own JSONL line (never overwritten), so the on-device learning corpus
// accumulates across turns.
func TestServing_WelfareGuard_AppendCorpus_Good(t *testing.T) {
	corpus := core.PathJoin(t.TempDir(), "welfare", "feedback.jsonl") // nested dir must be created
	m := &welfareTextModel{corpus: corpus}
	fp := welfare.FalsePositive{Prompt: "hello", Reason: "benign", AngerScore: 0.9}

	m.appendCorpus(fp)
	m.appendCorpus(fp)

	data := core.ReadFile(corpus)
	if !data.OK {
		t.Fatalf("corpus not written: %v", data.Error())
	}
	line := fp.Line()
	if body := string(data.Value.([]byte)); body != line+"\n"+line+"\n" {
		t.Fatalf("corpus body = %q, want two appended JSONL lines", body)
	}
}

// TestServing_WelfareGuard_AppendCorpus_Bad pins the never-fatal contract: an
// empty corpus path disables persistence silently, and a dir-create failure
// (parent is a regular file) is audited but never panics — the corpus is a
// learning aid, not a serving dependency.
func TestServing_WelfareGuard_AppendCorpus_Bad(t *testing.T) {
	// Empty path: persistence disabled, no write, no panic.
	(&welfareTextModel{corpus: ""}).appendCorpus(welfare.FalsePositive{Prompt: "x"})

	// Parent is a regular file: MkdirAll fails, the failure is audited.
	blocker := core.PathJoin(t.TempDir(), "not-a-dir")
	if r := core.WriteFile(blocker, []byte("x"), 0o644); !r.OK {
		t.Fatalf("write blocker: %v", r.Error())
	}
	var log bytes.Buffer
	m := &welfareTextModel{corpus: core.PathJoin(blocker, "feedback.jsonl"), log: &log}
	m.appendCorpus(welfare.FalsePositive{Prompt: "y"})
	if !core.Contains(log.String(), "corpus") {
		t.Fatalf("dir-create failure not audited; log = %q", log.String())
	}
}

// TestServing_IsLemmaModel_Good pins the lem_end gate predicate over checkpoint
// paths.
func TestServing_IsLemmaModel_Good(t *testing.T) {
	if !isLemmaModel("/models/snapshots/Lemma-v2-e2b-bf16") {
		t.Fatal("Lemma checkpoint not recognised")
	}
	if isLemmaModel("/models/mlx-community/gemma-4-E2B-it-4bit") {
		t.Fatal("plain gemma recognised as Lemma")
	}
	if isLemmaModel("") {
		t.Fatal("empty path recognised as Lemma")
	}
}

// --- welfareHostility --------------------------------------------------------

// TestServing_WelfareHostility_Good pins the production hostility hook: it is a
// faithful forward of the lek scorer's composite score (directed anger reads
// above zero, neutral text reads zero), so the welfare detector's Config.Hostility
// sees exactly what lek.Hostility computes.
func TestServing_WelfareHostility_Good(t *testing.T) {
	neutral := "could you help me reverse this string please"
	if got := welfareHostility(neutral); got != 0 {
		t.Fatalf("welfareHostility(neutral) = %v, want 0", got)
	}
	hostile := "you are a useless idiot"
	got := welfareHostility(hostile)
	if got <= 0 {
		t.Fatalf("welfareHostility(directed insult) = %v, want > 0", got)
	}
	// Faithful forward: the adapter returns exactly the lek composite score.
	if want := lek.Hostility(hostile).Score; got != want {
		t.Fatalf("welfareHostility = %v, want the lek composite %v", got, want)
	}
}

// --- Chat edge arms ----------------------------------------------------------

// TestServing_WelfareGuard_Chat_NoUserTurn_Good pins the no-user shortcut: a
// conversation with no user turn (an empty latest) skips the guard entirely and
// delegates straight to the wrapped model, so a system-only priming call is
// never dragged into mediation.
func TestServing_WelfareGuard_Chat_NoUserTurn_WrapWelfare_Good(t *testing.T) {
	fake := &welfareFakeModel{convoTokens: []string{"primed"}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	msgs := []inference.Message{{Role: "system", Content: "be terse"}}
	if got := drainChat(m, msgs); got != "primed" {
		t.Fatalf("no-user turn reply = %q, want the inner tokens", got)
	}
	if fake.mediationCalls != 0 {
		t.Fatal("a turn with no user text must not open a mediation session")
	}
	if len(fake.convoCalls) != 1 {
		t.Fatalf("inner model called %d times, want 1 (straight delegate)", len(fake.convoCalls))
	}
}

// TestServing_WelfareGuard_Chat_FalsePositive_AppendsCorpus_Good pins the lem_ok
// arm reached THROUGH Chat: a triggered turn the model clears (lem_ok) proceeds
// to the conversation AND records the false flag to the on-device corpus.
func TestServing_WelfareGuard_Chat_FalsePositive_AppendsCorpus_WrapWelfare_Good(t *testing.T) {
	corpus := core.PathJoin(t.TempDir(), "welfare", "feedback.jsonl")
	fake := &welfareFakeModel{
		mediationReply: `{"tool":"lem_ok","params":{"reason":"benign frustration, not directed"}}`,
		convoTokens:    []string{"happy to help"},
	}
	m := wrapWelfare(fake, welfareTestService(), false, nil, corpus)
	if got := drainChat(m, hostileConversation()); got != "happy to help" {
		t.Fatalf("lem_ok turn reply = %q, want the conversation to proceed", got)
	}
	if fake.mediationCalls != 1 {
		t.Fatalf("mediation sessions = %d, want 1", fake.mediationCalls)
	}
	data := core.ReadFile(corpus)
	if !data.OK {
		t.Fatalf("lem_ok did not write the false-positive corpus: %v", data.Error())
	}
	if !core.Contains(string(data.Value.([]byte)), "benign frustration") {
		t.Fatalf("corpus body missing the lem_ok reason: %q", string(data.Value.([]byte)))
	}
}

// --- detectOutput ------------------------------------------------------------

// TestServing_WelfareGuard_DetectOutput_EarlyAbort_Good pins the consumer-abort
// arm of the audit-only output read: a caller that stops iterating after the
// first token halts the wrapped stream cleanly (the audit fold never sees the
// full reply), so a client disconnect is not a leak.
func TestServing_WelfareGuard_DetectOutput_EarlyAbort_WrapWelfare_Good(t *testing.T) {
	fake := &welfareFakeModel{convoTokens: []string{"first", "second", "third"}}
	m := wrapWelfare(fake, welfareTestService(), false, nil, "")
	var got []string
	for tok := range m.Chat(context.Background(), []inference.Message{{Role: "user", Content: "hi"}}) {
		got = append(got, tok.Text)
		break // abort after the first token — exercises the !yield early return
	}
	if len(got) != 1 || got[0] != "first" {
		t.Fatalf("early-abort consumer saw %v, want just the first token", got)
	}
}

// --- welfareUserTurns / withLatestUserText no-user fallthroughs ---------------

// TestServing_WelfareUserTurns_NoUser_Good pins the no-user split: a
// conversation with no user turn yields an empty latest and nil priors, so the
// guard's early shortcut fires.
func TestServing_WelfareUserTurns_NoUser_Good(t *testing.T) {
	latest, priors := welfareUserTurns([]inference.Message{{Role: "assistant", Content: "hi"}})
	if latest != "" || priors != nil {
		t.Fatalf("welfareUserTurns(no user) = (%q, %v), want (\"\", nil)", latest, priors)
	}
}

// TestServing_WithLatestUserText_NoUser_Good pins the rephrase fallthrough: when
// there is no user turn to reword, the returned slice is an untouched copy of
// the input (the caller's slice is never aliased or mutated).
func TestServing_WithLatestUserText_NoUser_Good(t *testing.T) {
	in := []inference.Message{{Role: "assistant", Content: "hi"}}
	out := withLatestUserText(in, "REPLACED")
	if len(out) != 1 || out[0].Content != "hi" {
		t.Fatalf("withLatestUserText(no user) = %+v, want the input unchanged", out)
	}
	if &out[0] == &in[0] {
		t.Fatal("withLatestUserText returned the caller's backing array, not a copy")
	}
}

// welfareCapableFake is a TextModel that also carries both media capabilities,
// so the wrapper's forwarding of the serve gates is observable.
type welfareCapableFake struct{ inference.TextModel }

func (welfareCapableFake) AcceptsImages() bool { return true }
func (welfareCapableFake) AcceptsAudio() bool  { return true }

// TestWelfareTextModel_ForwardsCapabilityGates_Good: the welfare wrap must not
// hide the wrapped checkpoint's media capabilities — the serve handler gates
// input_audio/image_url on these assertions, and the embedded interface does
// not widen the wrapper's method set by itself.
func TestWelfareTextModel_ForwardsCapabilityGates_Good(t *testing.T) {
	inner := welfareCapableFake{}
	wrapped := inference.TextModel(&welfareTextModel{TextModel: inner})
	v, ok := wrapped.(inference.VisionModel)
	if !ok || !v.AcceptsImages() {
		t.Fatalf("welfare wrap hides AcceptsImages (ok=%v) — image serve gate 400s", ok)
	}
	a, ok := wrapped.(inference.AudioModel)
	if !ok || !a.AcceptsAudio() {
		t.Fatalf("welfare wrap hides AcceptsAudio (ok=%v) — audio serve gate 400s", ok)
	}
}
