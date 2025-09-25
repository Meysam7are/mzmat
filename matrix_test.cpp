/*
 * MIT License
 * Copyright (c) 2022-2025 Meysam Zare
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

 /**
  * @file matrix_tests.cpp
  * @brief Comprehensive test suite for the Matrix class and its iterators
  */

#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <string>
#include <cassert>
#include <format>
#include <chrono>

  // Include the matrix library headers
#include "zmat.h"

// Helper macros for testing
#define TEST_CASE(name) std::cout << "\n=== " << name << " ===\n"
#define SUBTEST(name) std::cout << "--- " << name << " ---\n"
#define ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            std::cerr << "Assertion failed: " << message << " (" << #condition << ")\n"; \
            std::exit(1); \
        } \
    } while (false)

// For timing operations
class Timer {
private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time;
    std::string operation_name;

public:
    Timer(const std::string& name) : operation_name(name) {
        start_time = std::chrono::high_resolution_clock::now();
    }

    ~Timer() {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
        std::cout << std::format("{} took {:.3f} ms\n", operation_name, duration / 1000.0);
    }
};

// Test functions
void test_matrix_construction();
void test_matrix_assignment();
void test_matrix_element_access();
void test_matrix_row_iterators();
void test_matrix_column_iterators();
void test_matrix_operations();
void test_matrix_views();
void test_matrix_performance();

int main2() {
    std::cout << "Running Matrix Class Test Suite\n";
    std::cout << "==============================\n";

    try {
        test_matrix_construction();
        test_matrix_assignment();
        test_matrix_element_access();
        test_matrix_row_iterators();
        test_matrix_column_iterators();
        test_matrix_operations();
        test_matrix_views();
        test_matrix_performance();

        std::cout << "\nAll tests passed successfully!\n";
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "\nTest failed with exception: " << e.what() << std::endl;
        return 1;
    }
}

void test_matrix_construction() {
    TEST_CASE("Matrix Construction");

    SUBTEST("Default constructor");
    {
        mz::Matrix<double> mat;
        ASSERT(mat.nrows() == 0 && mat.ncols() == 0, "Default matrix should be empty");
    }

    SUBTEST("Size constructor");
    {
        mz::Matrix<int> mat(3, 4); mat = 0;
        ASSERT(mat.nrows() == 3 && mat.ncols() == 4, "Matrix size should match constructor arguments");
        // Check that all elements are default-initialized to 0
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == 0, "Elements should be default-initialized to 0");
            }
        }
    }

    SUBTEST("Size and value constructor");
    {
		mz::Matrix<float> mat(2, 3); mat = 42.5f; // Initialize all elements to 42.5f
        ASSERT(mat.nrows() == 2 && mat.ncols() == 3, "Matrix size should match constructor arguments");
		
        // Check that all elements are initialized to the provided value
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == 42.5f, "Elements should be initialized to the specified value");
            }
        }
    }

    SUBTEST("Copy constructor");
    {
		mz::Matrix<int> mat1(2, 3); mat1 = 5;
        mz::Matrix<int> mat2(mat1);

        ASSERT(mat2.nrows() == mat1.nrows() && mat2.ncols() == mat1.ncols(),
            "Copied matrix should have same dimensions");

        // Check that elements were copied correctly
        for (int i = 0; i < mat1.nrows(); ++i) {
            for (int j = 0; j < mat1.ncols(); ++j) {
                ASSERT(mat1(i, j) == mat2(i, j), "Elements should be copied correctly");
            }
        }

        // Check that modifying one doesn't affect the other
        mat1(0, 0) = 100;
        ASSERT(mat2(0, 0) != 100, "Matrices should be independent after copy");
    }

    SUBTEST("Move constructor");
    {
        mz::Matrix<int> mat1(2, 3); mat1 = 5;
        int rows = mat1.nrows();
        int cols = mat1.ncols();

        mz::Matrix<int> mat2(std::move(mat1));

        ASSERT(mat2.nrows() == rows && mat2.ncols() == cols, "Moved matrix should have correct dimensions");
        ASSERT(mat2(0, 0) == 5, "Elements should be moved correctly");

        // mat1 should be in a valid but unspecified state
        // Often it will be an empty matrix
    }
}

void test_matrix_assignment() {
    TEST_CASE("Matrix Assignment");

    SUBTEST("Copy assignment");
    {
		mz::Matrix<double> mat1(2, 3); mat1 = 7.0;
        mz::Matrix<double> mat2;
        mat2 = mat1;

        ASSERT(mat2.nrows() == mat1.nrows() && mat2.ncols() == mat1.ncols(),
            "Assigned matrix should have same dimensions");

        // Check that elements were copied correctly
        for (int i = 0; i < mat1.nrows(); ++i) {
            for (int j = 0; j < mat1.ncols(); ++j) {
                ASSERT(mat1(i, j) == mat2(i, j), "Elements should be copied correctly");
            }
        }

        // Check that modifying one doesn't affect the other
        mat1(0, 0) = 100.0;
        ASSERT(mat2(0, 0) != 100.0, "Matrices should be independent after assignment");
    }

    SUBTEST("Move assignment");
    {
        mz::Matrix<int> mat1(2, 3); mat1 = 5; // Initialize all elements to 5
		
        int rows = mat1.nrows();
        int cols = mat1.ncols();

        mz::Matrix<int> mat2;
        mat2 = std::move(mat1);

        ASSERT(mat2.nrows() == rows && mat2.ncols() == cols, "Moved matrix should have correct dimensions");
        ASSERT(mat2(0, 0) == 5, "Elements should be moved correctly");

        // mat1 should be in a valid but unspecified state
    }

    SUBTEST("Value assignment");
    {
        mz::Matrix<int> mat(3, 4);  mat = 42;
       

        // Check that all elements are set to the assigned value
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == 42, "All elements should be set to the assigned value");
            }
        }
    }

    SUBTEST("Self-assignment");
    {
        mz::Matrix<int> mat(2, 2); mat = 5; // Initialize all elements to 5
		
        mat = mat; // Self-assignment

        ASSERT(mat.nrows() == 2 && mat.ncols() == 2, "Matrix dimensions should not change after self-assignment");
        ASSERT(mat(0, 0) == 5, "Elements should remain unchanged after self-assignment");
    }
}

void test_matrix_element_access() {
    TEST_CASE("Matrix Element Access");

    SUBTEST("Operator ()");
    {
        mz::Matrix<int> mat(3, 4);

        // Set elements using operator()
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        // Check elements using operator()
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == i * 10 + j, "Element should be accessible with operator()");
            }
        }
    }

    SUBTEST("Operator [] (row access)");
    {
        mz::Matrix<int> mat(3, 4);

        // Set elements using operator[]
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat[i][j] = i * 10 + j;
            }
        }

        // Check elements using operator[]
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat[i][j] == i * 10 + j, "Element should be accessible with operator[]");
            }
        }
    }

    SUBTEST("Const element access");
    {
        mz::Matrix<int> mat(2, 2);
        mat(0, 0) = 1; mat(0, 1) = 2;
        mat(1, 0) = 3; mat(1, 1) = 4;

        const mz::Matrix<int>& const_mat = mat;

        // Access using operator()
        ASSERT(const_mat(0, 0) == 1, "Const element should be accessible with operator()");
        ASSERT(const_mat(0, 1) == 2, "Const element should be accessible with operator()");
        ASSERT(const_mat(1, 0) == 3, "Const element should be accessible with operator()");
        ASSERT(const_mat(1, 1) == 4, "Const element should be accessible with operator()");

        // Access using operator[]
        ASSERT(const_mat[0][0] == 1, "Const element should be accessible with operator[]");
        ASSERT(const_mat[0][1] == 2, "Const element should be accessible with operator[]");
        ASSERT(const_mat[1][0] == 3, "Const element should be accessible with operator[]");
        ASSERT(const_mat[1][1] == 4, "Const element should be accessible with operator[]");
    }
}

void test_matrix_row_iterators() {
    TEST_CASE("Matrix Row Iterators");

    SUBTEST("Basic row iteration");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        // Test row_iterator using range-based for loop
        int row_index = 0;
        auto row_it = mat.row_iterator();
        for (const auto& row : row_it) {
            ASSERT(row.size() == mat.ncols(), "Row span should have correct size");

            for (size_t j = 0; j < row.size(); ++j) {
                ASSERT(row[j] == row_index * 10 + j, "Row elements should match expected values");
            }

            row_index++;
        }
        ASSERT(row_index == mat.nrows(), "Iterator should visit all rows");
    }

    SUBTEST("Modifying elements via row iterators");
    {
        mz::Matrix<int> mat(3, 4, 0);

        // Modify elements using row_iterator
        auto row_it = mat.row_iterator();
        int row_index = 0;
        for (auto row : row_it) {
            for (int j = 0; j < row.size(); ++j) {
                row[j] = row_index * 10 + j;
            }
            row_index++;
        }

        // Verify that changes were applied to the matrix
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == i * 10 + j, "Matrix should reflect changes made via iterators");
            }
        }
    }

    SUBTEST("Const row iteration");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        const mz::Matrix<int>& const_mat = mat;
        auto const_row_it = const_mat.row_iterator();

        int row_index = 0;
        for (const auto& row : const_row_it) {
            ASSERT(row.size() == mat.ncols(), "Row span should have correct size");

            for (size_t j = 0; j < row.size(); ++j) {
                ASSERT(row[j] == row_index * 10 + j, "Row elements should match expected values");
            }

            row_index++;
        }
    }

    SUBTEST("Row iterator with STL algorithms");
    {
        mz::Matrix<int> mat(3, 5); mat = 0;

        // Fill matrix with sequential numbers
        int counter = 0;
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = counter++;
            }
        }

        // Use std::count_if to count rows where all elements are less than 10
        auto row_it = mat.row_iterator();
        auto count = std::count_if(row_it.begin(), row_it.end(),
            [](const auto& row) {
                return std::all_of(row.begin(), row.end(), [](int val) { return val < 10; });
            }
        );


        std::vector<int> row_sums;
        std::transform(row_it.begin(), row_it.end(), std::back_inserter(row_sums),
            [](const auto& col) {
                return std::accumulate(col.begin(), col.end(), 0);
            }
        );

        ASSERT(count == 2, "Should correctly count rows where all elements < 10");
        ASSERT(row_sums.size() == mat.nrows(), "Should compute sum for each column");
        ASSERT(row_sums[0] == 10, "Row 0 sum should be correct");  // 0 + 3 + 6 = 9
        ASSERT(row_sums[1] == 35, "Row 1 sum should be correct"); // 1 + 4 + 7 = 12
        ASSERT(row_sums[2] == 60, "Row 2 sum should be correct"); // 2 + 5 + 8 = 15

    }
}

void test_matrix_column_iterators() {
    TEST_CASE("Matrix Column Iterators");

    SUBTEST("Basic column iteration");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }
        // Test col_iterator using range-based for loop
        int col_index = 0;
        auto col_it = mat.col_iterator();
        for (const auto& col : col_it) {
            ASSERT(col.size() == mat.nrows(), "Column slice should have correct size");

            for (int i = 0; i < col.size(); ++i) {
                ASSERT(col[i] == i * 10 + col_index, "Column elements should match expected values");
            }

            col_index++;
        }
        ASSERT(col_index == mat.ncols(), "Iterator should visit all columns");

    }

    SUBTEST("Modifying elements via column iterators");
    {
        mz::Matrix<int> mat(3, 4); mat = 0;
        // Modify elements using col_iterator
        auto col_it = mat.col_iterator();
        int col_index = 0;
        for (auto col : col_it) {
            for (int i = 0; i < col.size(); ++i) {
                col[i] = i * 10 + col_index;
            }
            col_index++;
        }

        // Verify that changes were applied to the matrix
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                ASSERT(mat(i, j) == i * 10 + j, "Matrix should reflect changes made via iterators");
            }
        }

    }

    SUBTEST("Const column iteration");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }
        const mz::Matrix<int>& const_mat = mat;
        auto const_col_it = const_mat.col_iterator();

        int col_index = 0;
        for (const auto& col : const_col_it) {
            ASSERT(col.size() == mat.nrows(), "Column slice should have correct size");

            for (size_t i = 0; i < col.size(); ++i) {
                ASSERT(col[i] == i * 10 + col_index, "Column elements should match expected values");
            }

            col_index++;
        }

    }

    SUBTEST("Column iterator with STL algorithms");
    {
        mz::Matrix<int> mat(5, 3); mat = 0;

        // Fill matrix with sequential numbers
        int counter = 0;
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = counter++;
            }
        }
        // Use std::transform to compute column sums
        auto col_it = mat.col_iterator();

        auto count = std::count_if(col_it.begin(), col_it.end(),
            [](const auto& row) {
                return std::all_of(row.begin(), row.end(), [](int val) { return val < 14; });
            }
        );


        std::vector<int> column_sums;
        std::transform(col_it.begin(), col_it.end(), std::back_inserter(column_sums),
            [](const auto& col) {
                return std::accumulate(col.begin(), col.end(), 0);
            }
        );

        ASSERT(count == 2, "Should correctly count rows where all elements < 10");
        ASSERT(column_sums.size() == mat.ncols(), "Should compute sum for each column");
        ASSERT(column_sums[0] == 30, "Column 0 sum should be correct");  // 0 + 3 + 6 = 9
        ASSERT(column_sums[1] == 35, "Column 1 sum should be correct"); // 1 + 4 + 7 = 12
        ASSERT(column_sums[2] == 40, "Column 2 sum should be correct"); // 2 + 5 + 8 = 15
    }
}

void test_matrix_operations() {
    TEST_CASE("Matrix Operations");

    SUBTEST("Matrix addition");
    {
        mz::Matrix<int> mat1(2, 3); mat1 = 5;
		mz::Matrix<int> mat2(2, 3); mat2 = 3;

        mz::Matrix<int> result = mat1 + mat2;

        ASSERT(result.nrows() == 2 && result.ncols() == 3, "Result should have correct dimensions");

        for (int i = 0; i < result.nrows(); ++i) {
            for (int j = 0; j < result.ncols(); ++j) {
                ASSERT(result(i, j) == 8, "Addition should add corresponding elements");
            }
        }
    }

    SUBTEST("Matrix subtraction");
    {
        mz::Matrix<int> mat1(2, 3); mat1 = 8;
        mz::Matrix<int> mat2(2, 3); mat2 = 3;

        mz::Matrix<int> result = mat1 - mat2;

        ASSERT(result.nrows() == 2 && result.ncols() == 3, "Result should have correct dimensions");

        for (int i = 0; i < result.nrows(); ++i) {
            for (int j = 0; j < result.ncols(); ++j) {
                ASSERT(result(i, j) == 5, "Subtraction should subtract corresponding elements");
            }
        }
    }

    SUBTEST("Matrix-scalar multiplication");
    {
        mz::Matrix<int> mat(2, 3); mat = 4;

        // Matrix * scalar
        mz::Matrix<int> result1 = mat * 3;

        ASSERT(result1.nrows() == 2 && result1.ncols() == 3, "Result should have correct dimensions");

        for (int i = 0; i < result1.nrows(); ++i) {
            for (int j = 0; j < result1.ncols(); ++j) {
                ASSERT(result1(i, j) == 12, "Matrix * scalar should multiply each element");
            }
        }

        // scalar * Matrix (commutative)
        mz::Matrix<int> result2 = 3 * mat;

        ASSERT(result2.nrows() == 2 && result2.ncols() == 3, "Result should have correct dimensions");

        for (int i = 0; i < result2.nrows(); ++i) {
            for (int j = 0; j < result2.ncols(); ++j) {
                ASSERT(result2(i, j) == 12, "scalar * Matrix should multiply each element");
            }
        }
    }

    SUBTEST("Matrix-scalar division");
    {
        mz::Matrix<int> mat(2, 3); mat = 12;

        mz::Matrix<int> result = mat / 3;

        ASSERT(result.nrows() == 2 && result.ncols() == 3, "Result should have correct dimensions");

        for (int i = 0; i < result.nrows(); ++i) {
            for (int j = 0; j < result.ncols(); ++j) {
                ASSERT(result(i, j) == 4, "Matrix / scalar should divide each element");
            }
        }
    }

    SUBTEST("Matrix-scalar addition");
    {
        mz::Matrix<int> mat(2, 3); mat = 5;

        // Matrix + scalar
        mz::Matrix<int> result1 = mat + 3;

        for (int i = 0; i < result1.nrows(); ++i) {
            for (int j = 0; j < result1.ncols(); ++j) {
                ASSERT(result1(i, j) == 8, "Matrix + scalar should add to each element");
            }
        }

        // scalar + Matrix (commutative)
        mz::Matrix<int> result2 = 3 + mat;

        for (int i = 0; i < result2.nrows(); ++i) {
            for (int j = 0; j < result2.ncols(); ++j) {
                ASSERT(result2(i, j) == 8, "scalar + Matrix should add to each element");
            }
        }
    }

    SUBTEST("Matrix-scalar subtraction");
    {
		mz::Matrix<int> mat(2, 3); mat = 8;

        // Matrix - scalar
        mz::Matrix<int> result1 = mat - 3;

        for (int i = 0; i < result1.nrows(); ++i) {
            for (int j = 0; j < result1.ncols(); ++j) {
                ASSERT(result1(i, j) == 5, "Matrix - scalar should subtract from each element");
            }
        }

        // scalar - Matrix (not commutative)
        mz::Matrix<int> result2 = 10 - mat;

        for (int i = 0; i < result2.nrows(); ++i) {
            for (int j = 0; j < result2.ncols(); ++j) {
                ASSERT(result2(i, j) == 2, "scalar - Matrix should subtract each element from scalar");
            }
        }
    }

    SUBTEST("Matrix dot product");
    {
        // Create matrices A(2x3) and B(3x2)
        mz::Matrix<int> A(2, 3);
        mz::Matrix<int> B(3, 2);

        // Fill A with values
        A(0, 0) = 1; A(0, 1) = 2; A(0, 2) = 3;
        A(1, 0) = 4; A(1, 1) = 5; A(1, 2) = 6;

        // Fill B with values
        B(0, 0) = 7;  B(0, 1) = 8;
        B(1, 0) = 9;  B(1, 1) = 10;
        B(2, 0) = 11; B(2, 1) = 12;

        // Calculate C = A·B (matrix multiplication)
        mz::Matrix<int> C = dot<int>(A, B);

        // Expected result:
        // C(0,0) = 1*7 + 2*9 + 3*11 = 58
        // C(0,1) = 1*8 + 2*10 + 3*12 = 64
        // C(1,0) = 4*7 + 5*9 + 6*11 = 139
        // C(1,1) = 4*8 + 5*10 + 6*12 = 154

        ASSERT(C.nrows() == 2 && C.ncols() == 2, "Dot product should have correct dimensions");
        ASSERT(C(0, 0) == 58, "Dot product element (0,0) should be correct");
        ASSERT(C(0, 1) == 64, "Dot product element (0,1) should be correct");
        ASSERT(C(1, 0) == 139, "Dot product element (1,0) should be correct");
        ASSERT(C(1, 1) == 154, "Dot product element (1,1) should be correct");
    }
}

void test_matrix_views() {
    TEST_CASE("Matrix Views");

    SUBTEST("Row spans");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        // Get row spans and verify they match the matrix rows
        for (int i = 0; i < mat.nrows(); ++i) {
            auto row = mat.row_span(i);
            ASSERT(row.size() == mat.ncols(), "Row span size should match matrix columns");

            for (size_t j = 0; j < row.size(); ++j) {
                ASSERT(row[j] == mat(i, j), "Row span should match matrix row");
            }
        }

        // Modify through row span
        auto row1 = mat.row_span(1);
        for (int j = 0; j < row1.size(); ++j) {
            row1[j] = 100 + j;
        }

        // Check that changes were applied to the matrix
        for (int j = 0; j < mat.ncols(); ++j) {
            ASSERT(mat(1, j) == 100 + j, "Changes through row span should be reflected in matrix");
        }
    }

    SUBTEST("Column slices");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        // Get column slices and verify they match the matrix columns
        for (int j = 0; j < mat.ncols(); ++j) {
            auto col = mat.col_slice(j);
            ASSERT(col.size() == mat.nrows(), "Column slice size should match matrix rows");

            for (int i = 0; i < col.size(); ++i) {
                ASSERT(col[i] == mat(i, j), "Column slice should match matrix column");
            }
        }

        // Modify through column slice
        auto col1 = mat.col_slice(1);
        for (int i = 0; i < col1.size(); ++i) {
            col1[i] = 100 + i;
        }

        // Check that changes were applied to the matrix
        for (int i = 0; i < mat.nrows(); ++i) {
            ASSERT(mat(i, 1) == 100 + i, "Changes through column slice should be reflected in matrix");
        }
    }

    SUBTEST("Const views");
    {
        mz::Matrix<int> mat(3, 4);
        for (int i = 0; i < mat.nrows(); ++i) {
            for (int j = 0; j < mat.ncols(); ++j) {
                mat(i, j) = i * 10 + j;
            }
        }

        const mz::Matrix<int>& const_mat = mat;

        // Get const row span
        auto const_row = const_mat.row_span(1);
        ASSERT(const_row.size() == mat.ncols(), "Const row span size should match matrix columns");

        for (size_t j = 0; j < const_row.size(); ++j) {
            ASSERT(const_row[j] == mat(1, j), "Const row span should match matrix row");
        }

        // Get const column slice
        auto const_col = const_mat.col_slice(2);
        ASSERT(const_col.size() == mat.nrows(), "Const column slice size should match matrix rows");

        for (size_t i = 0; i < const_col.size(); ++i) {
            ASSERT(const_col[i] == mat(i, 2), "Const column slice should match matrix column");
        }
    }

    SUBTEST("Out-of-bounds view access");
    {
        mz::Matrix<int> mat(3, 4);

        // Test row span for out-of-bounds access
        auto invalid_row = mat.row_span(10); // Beyond matrix dimensions
        ASSERT(invalid_row.size() == 0, "Out-of-bounds row span should be empty");
        ASSERT(invalid_row.data() == nullptr, "Out-of-bounds row span should have null data pointer");

        // Test column slice for out-of-bounds access
        auto invalid_col = mat.col_slice(10); // Beyond matrix dimensions
        ASSERT(invalid_col.size() == 0, "Out-of-bounds column slice should be empty");
        ASSERT(invalid_col.data() == nullptr, "Out-of-bounds column slice should have null data pointer");
    }
}

void test_matrix_performance() {
    TEST_CASE("Matrix Performance");

    SUBTEST("Large matrix operations");
    {
        const int size = 500; // 500x500 matrix

        {
            Timer timer("Matrix creation and initialization");
			mz::Matrix<double> large_mat(size, size); large_mat = 1.0;
        }

		mz::Matrix<double> mat1(size, size); mat1 = 2.0;
		mz::Matrix<double> mat2(size, size); mat2 = 3.0;

        {
            Timer timer("Matrix addition");
            mz::Matrix<double> result = mat1 + mat2;
            ASSERT(result(0, 0) == 5.0, "Addition result should be correct");
        }

        {
            Timer timer("Matrix-scalar multiplication");
            mz::Matrix<double> result = mat1 * 3.0;
            ASSERT(result(0, 0) == 6.0, "Multiplication result should be correct");
        }

        {
            Timer timer("Matrix element access");
            double sum = 0.0;
            for (int i = 0; i < mat1.nrows(); ++i) {
                for (int j = 0; j < mat1.ncols(); ++j) {
                    sum += mat1(i, j);
                }
            }
            ASSERT(sum == size * size * 2.0, "Sum should be correct");
        }

        {
            Timer timer("Row iterator traversal");
            double sum = 0.0;
            auto row_it = mat1.row_iterator();
            for (const auto& row : row_it) {
                for (size_t j = 0; j < row.size(); ++j) {
                    sum += row[j];
                }
            }
            ASSERT(sum == size * size * 2.0, "Sum should be correct");
        }
        {
            Timer timer("Column iterator traversal");
            double sum = 0.0;
            auto col_it = mat1.col_iterator();
            for (const auto& col : col_it) {
                for (int i = 0; i < col.size(); ++i) {
                    sum += col[i];
                }
            }
            ASSERT(sum == size * size * 2.0, "Sum should be correct");
        }
/*
*/

        // Create matrices for dot product test
        const int dot_size = 200; // Smaller size for dot product
		mz::Matrix<double> mat_a(dot_size, dot_size); mat_a = 1.0;
		mz::Matrix<double> mat_b(dot_size, dot_size); mat_b = 1.0;

        {
            Timer timer("Matrix dot product");
            mz::Matrix<double> result = dot<double>(mat_a, mat_b);
            ASSERT(result(0, 0) == static_cast<double>(dot_size), "Dot product result should be correct");
        }
    }
}

