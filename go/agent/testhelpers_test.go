// SPDX-Licence-Identifier: EUPL-1.2

package agent

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/eval/datapipe"
	"github.com/dappcore/go-inference/go/serving"
	"github.com/dappcore/go-store/go"
)

func requireResultOK(t testing.TB, r core.Result) {
	t.Helper()
	if !r.OK {
		t.Fatalf("unexpected result error: %s", r.Error())
	}
}

func assertResultOK(t testing.TB, r core.Result) {
	t.Helper()
	if !r.OK {
		t.Errorf("unexpected result error: %s", r.Error())
	}
}

func assertResultError(t testing.TB, r core.Result, contains ...string) {
	t.Helper()
	if r.OK {
		t.Fatalf("expected result error, got OK value %#v", r.Value)
	}
	if len(contains) > 0 && contains[0] != "" && !core.Contains(r.Error(), contains[0]) {
		t.Fatalf("expected result error containing %q, got %q", contains[0], r.Error())
	}
}

func mustJSONUnmarshalBytes(t testing.TB, data []byte, out any) {
	t.Helper()
	if r := core.JSONUnmarshal(data, out); !r.OK {
		t.Fatalf("unmarshal error: %v", r.Value.(error))
	}
}

type fakeInfluxRecorder struct {
	mu     sync.Mutex
	writes []string
}

func (r *fakeInfluxRecorder) writeCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.writes)
}

func newFakeInflux(t testing.TB, queries map[string][]map[string]any, writeStatus int) (*datapipe.InfluxClient, *fakeInfluxRecorder) {
	t.Helper()
	rec := &fakeInfluxRecorder{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v3/write_lp":
			rBody := readAll(r.Body)
			body := []byte{}
			if rBody.OK {
				body = rBody.Value.([]byte)
			}
			rec.mu.Lock()
			rec.writes = append(rec.writes, string(body))
			rec.mu.Unlock()
			if writeStatus == 0 {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			w.WriteHeader(writeStatus)
		case "/api/v3/query_sql":
			rBody := readAll(r.Body)
			body := []byte{}
			if rBody.OK {
				body = rBody.Value.([]byte)
			}
			sql := string(body)
			rows := []map[string]any{}
			for key, value := range queries {
				if core.Contains(sql, key) {
					rows = value
					break
				}
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(core.JSONMarshalString(rows)))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(server.Close)
	return datapipe.NewInfluxClient(server.URL, "test"), rec
}

func newStoreDuckDB(t testing.TB) *store.DuckDB {
	t.Helper()
	rOpen := store.OpenDuckDBReadWrite(core.JoinPath(t.TempDir(), "store.duckdb"))
	requireResultOK(t, rOpen)
	db := rOpen.Value.(*store.DuckDB)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

// testBackend is a fake serving.Backend for exercising the agent loop without
// a live model.
type testBackend struct {
	name      string
	available bool
	result    serving.Result
	err       error
}

func (b *testBackend) Name() string {
	if b.name == "" {
		return "test"
	}
	return b.name
}

func (b *testBackend) Available() bool { return b.available }

func (b *testBackend) Generate(_ context.Context, prompt string, _ serving.GenOpts) core.Result {
	if b.err != nil {
		return core.Fail(b.err)
	}
	if b.result.Text != "" {
		return core.Ok(b.result)
	}
	return core.Ok(serving.Result{Text: prompt})
}

func (b *testBackend) Chat(_ context.Context, messages []serving.Message, _ serving.GenOpts) core.Result {
	if b.err != nil {
		return core.Fail(b.err)
	}
	if b.result.Text != "" {
		return core.Ok(b.result)
	}
	if len(messages) == 0 {
		return core.Ok(serving.Result{})
	}
	return core.Ok(serving.Result{Text: messages[len(messages)-1].Content})
}

func sampleCheckpoint() Checkpoint {
	return Checkpoint{
		RemoteDir: "/remote/adapters",
		Filename:  "0000010_adapters.safetensors",
		Dirname:   "adapters-1b",
		Iteration: 10,
		ModelTag:  "gemma-3-1b",
		Label:     "G1 @10",
		RunID:     "g1-capability-auto",
	}
}

func sampleProbeResult() ProbeResult {
	return ProbeResult{
		Accuracy: 100,
		Correct:  1,
		Total:    1,
		ByCategory: map[string]CategoryResult{
			"arithmetic": {Correct: 1, Total: 1},
		},
		Probes: map[string]SingleProbeResult{
			"p1": {Passed: true, Response: "ok"},
		},
	}
}
