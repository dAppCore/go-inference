package icons

import core "github.com/dappcore/go"

func ExamplePlaceholder() {
	icon := Placeholder()

	core.Println(len(icon) > 0)
	core.Println(icon[0])
	// Output:
	// true
	// 137
}
