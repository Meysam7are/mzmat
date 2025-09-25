# mzmat

A modern, header-only C++20 matrix library for scientific and numerical computing. **mzmat** provides a flexible, high-performance matrix class with advanced features, iterator support, and seamless integration with STL algorithms.

## Features

- **Generic Matrix Class**: Template-based, supports any arithmetic type.
- **Memory Safety**: Smart pointer management for automatic memory and view handling.
- **Row & Column Iterators**: STL-compatible iterators for rows and columns.
- **Matrix Views**: Efficient, non-owning views (spans and slices) for submatrices.
- **Elementwise Operations**: Arithmetic, assignment, and comparison.
- **Linear Algebra**: Matrix addition, subtraction, multiplication (dot product), and scalar operations.
- **Statistical Functions**: Built-in row/column sum and more.
- **Performance**: Optimized for cache locality and minimal allocations.
- **C++20 Concepts**: Type safety and expressive interfaces.

## Installation

This is a header-only library. Just clone and include:
```
git clone https://github.com/yourusername/mzmat.git
```

Add the `mzmat` directory to your include path and use:
```
#include "mzmat/zmat.h"
```


Compile your project with C++20 support:
```
g++ -std=c++20 your_program.cpp -I path/to/mzmat
```


## Quick Start

### Creating a Matrix
```
#include "mzmat/zmat.h"
mz::Matrix<int> mat(3, 4); // 3x4 integer matrix mat = 42;                  // Set all elements to 42
```


### Element Access
```
mat(0, 1) = 7;             // Set element at row 0, column 1
int x = mat(2, 3);         // Get element at row 2, column 3
mat[1][2] = 99;            // Pointer-like row access
```


### Matrix Operations
```
mz::Matrix<int> A(2, 3), B(2, 3); A = 1; B = 2; auto C = A + B;            // Elementwise addition
auto D = A * 5;            // Scalar multiplication
```


### Iterating Rows and Columns
```
auto row_it = mat.row_iterator();
for (const auto& row : row_it) {
    for (size_t j = 0; j < row.size(); ++j)
        stdcout << row[j] << " "; stdcout << "\n";
}
auto col_it = mat.col_iterator();
for (const auto& col : col_it) {
    for (size_t i = 0; i < col.size(); ++i)
        stdcout << col[i] << " "; stdcout << "\n";
}
```


### Using Matrix Views
```
auto row = mat.row_span(1); // Non-owning view of row 1
auto col = mat.col_slice(2); // Non-owning view of column 2
auto sub = mat.column_view(1,4) // Non-owning matrix view of 4 columns starting at column 1 
```


### STL Algorithm Integration
```
auto row_it = mat.row_iterator();
std::vector<int> row_sums;
std::transform(row_it.begin(), row_it.end(), stdback_inserter(row_sums),
    [](const auto& row) { return stdaccumulate(row.begin(), row.end(), 0); });

auto col_it = mat.col_iterator();
auto count = stdcount_if(col_it.begin(), col_it.end(),
    [](const auto& col) { return stdall_of(col.begin(), col.end(), [](int v) { return v > 0; }); });
```


## License

MIT License. See [LICENSE](LICENSE) for details.

## Author

Meysam Zare (c) 2022-2025

## Contributing

Contributions, bug reports, and feature requests are welcome! Please open an issue or submit a pull request.

---

**mzmat** is built on top of [mzlib](https://github.com/yourusername/mzlib) and extends its capabilities for matrix operations and scientific computing.

---

If you need more advanced usage or API documentation, see the header files and the test suite in `matrix_test.cpp`.





