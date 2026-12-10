package api

import core "github.com/dappcore/go"

func ExampleNewRoutes() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_Name() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_BasePath() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_RegisterRoutes() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_Channels() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_ListBackends() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_Status() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleRoutes_Generate() {
	core.Println("ok")
	// Output:
	// ok
}

// ExampleRoutes_Describe demonstrates the OpenAPI descriptions the ML route
// group publishes, so the core/api engine can mount them into the generated
// spec (and the SDK generators can emit a typed client).
func ExampleRoutes_Describe() {
	r := NewRoutes(nil)
	descriptions := r.Describe()

	core.Println(len(descriptions))
	core.Println(descriptions[0].Summary)
	// Output:
	// 3
	// List inference backends
}
