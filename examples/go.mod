module github.com/dappcore/go-inference/examples

go 1.26.2

// Standalone consumers resolve the released module (tag go/v0.12.0). Inside
// this repository the root go.work overrides this with the live ./go tree,
// so examples always build against the code you are reading.
require github.com/dappcore/go-inference/go v0.14.1-0.20261210121324-dd1db0c5e6d3

require (
	github.com/dappcore/go v0.21.0
	github.com/ebitengine/purego v0.10.1 // indirect
	github.com/tmc/apple v0.6.12 // indirect
	golang.org/x/sys v0.47.0 // indirect
	golang.org/x/text v0.40.0 // indirect
)

require (
	github.com/dappcore/go-cgo/go v0.12.0 // indirect
	github.com/dappcore/go-i18n/go v0.15.1 // indirect
	github.com/dappcore/go-io/go v0.16.3 // indirect
	github.com/dappcore/go-log/go v0.14.0 // indirect
	github.com/dappcore/go-process/go v0.17.1 // indirect
)
