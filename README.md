# line_simplify_brute

Simplify a line by searching all possible options. Can reduce 1500 points to 40 in about 1 second using 35MB of memory. The points need to be sorted.

```
import numpy as np
from line_simplify_brute import simplify_coords_brute

data = np.sort(np.random.rand(1500, 2), axis=0)
simplify_coords_brute(data, 40)
```

## Testing on sample data
597 points reduced to 41 using different algorithms:

![line simplified](example/simplified.svg)

![error percentiles](example/percentile_error.svg)

Brute force search gives the lowest average error.