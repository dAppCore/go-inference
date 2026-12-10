module github.com/dappcore/go-inference/examples/sdk/go

go 1.23

require github.com/dappcore/go-inference/go/lemsdk v0.0.0

// The client is GENERATED locally by `task sdk` (build/sdk is gitignored) —
// the replace points this demo at that output; a published SDK would be a
// normal require.
replace github.com/dappcore/go-inference/go/lemsdk => ../../../build/sdk/go
