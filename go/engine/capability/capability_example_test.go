package capability

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

func ExampleCapabilityReportForBackend() {
	backend := &capabilityTestBackend{
		name:      "local",
		available: true,
		report: inference.CapabilityReport{
			Runtime:      inference.RuntimeIdentity{Backend: "local"},
			Available:    true,
			Capabilities: []inference.Capability{inference.SupportedCapability(inference.CapabilityGenerate, inference.CapabilityGroupModel)},
		},
	}
	report := CapabilityReportForBackend("local", backend)
	core.Println(report.Available, report.Supports(inference.CapabilityGenerate))
	// Output:
	// true true
}
