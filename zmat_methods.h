#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_METHODS2_FILE
#define ZMAT_METHODS2_FILE

#pragma once
#include <algorithm>
#include <cstdint>
#include "Vector.h"
#include "zmat.h"


namespace mz {
    //---------------------------------------------------------------------
    // Matrix Summation Methods
    //---------------------------------------------------------------------

    /**
     * @brief Computes the sum of each column in an integer matrix
     *
     * For each column, calculates the sum of all elements in that column.
     * Uses int64_t to avoid overflow with large integer matrices.
     *
     * @tparam T Matrix element type (must be integral)
     * @param M Input matrix
     * @return Vector containing the sum of each column
     */
    template <class T> requires (std::is_integral_v<T>)
        inline mz::Vector<int64_t> r_sum(const mz::Matrix<T>& M) noexcept {
        using const_pointer = typename mz::Matrix<T>::const_pointer;

        size_type numRows = M.nrows();
        size_type numCols = M.ncols();

        // Initialize result vector with zeros
        mz::Vector<int64_t> result(numCols, 0);

        // Sum each column
        for (size_type r = 0; r < numRows; r++) {
            const_pointer row = M[r];
            for (size_type c = 0; c < numCols; c++) {
                result[c] += static_cast<int64_t>(row[c]);
            }
        }

        return result;
    }

    /**
     * @brief Computes the sum of each row in an integer matrix
     *
     * For each row, calculates the sum of all elements in that row.
     * Uses int64_t to avoid overflow with large integer matrices.
     *
     * @tparam T Matrix element type (must be integral)
     * @param M Input matrix
     * @return Vector containing the sum of each row
     */
    template <typename T> requires (std::is_integral_v<T>)
        mz::Vector<int64_t> c_sum(const mz::Matrix<T>& M) noexcept {
        using const_pointer = typename mz::Matrix<T>::const_pointer;

        size_type numRows = M.nrows();
        size_type numCols = M.ncols();

        // Initialize result vector with zeros
        mz::Vector<int64_t> result(numRows, 0);

        // Sum each row
        for (size_type r = 0; r < numRows; r++) {
            const_pointer row = M[r];
            int64_t rowSum = 0;

            // Compute sum of current row
            for (size_type c = 0; c < numCols; c++) {
                rowSum += static_cast<int64_t>(row[c]);
            }

            result[r] = rowSum;
        }

        return result;
    }

    //---------------------------------------------------------------------
    // Matrix Comparison Methods
    //---------------------------------------------------------------------

    /**
     * @brief Compares two matrices after sorting their rows lexicographically
     *
     * This function first checks if the matrices have the same dimensions,
     * then sorts the rows of each matrix lexicographically and compares
     * the sorted matrices row by row.
     *
     * @tparam T Matrix element type
     * @param L First matrix
     * @param R Second matrix
     * @return -1 if L < R, 1 if L > R, 0 if equal after sorting
     */
    template<typename T>
    int compare_sorted(mz::Matrix<T> const& L, mz::Matrix<T> const& R)
    {
        auto numRowsL = L.nrows();
        auto numColsL = L.ncols();
        auto numRowsR = R.nrows();
        auto numColsR = R.ncols();

        // First compare dimensions
        if (numRowsL < numRowsR) return -1;
        if (numRowsL > numRowsR) return 1;
        if (numColsL < numColsR) return -1;
        if (numColsL > numColsR) return 1;

        // If we get here, the matrices have the same dimensions
        // Create index arrays for sorting
        mz::Vector<int> indices(numRowsL * 2);
        auto indexL = indices.data();
        auto indexR = indexL + numRowsL;

        // Initialize index arrays
        for (int r = 0; r < numRowsL; r++) {
            indexL[r] = r;
            indexR[r] = r;
        }

        // Sort indices based on lexicographic row ordering
        std::sort(indexL, indexL + numRowsL,
            [&](int i, int j) noexcept -> bool { return L.lexle(i, j); });

        std::sort(indexR, indexR + numRowsL,
            [&](int i, int j) noexcept -> bool { return R.lexle(i, j); });

        // Compare sorted rows
        for (int r = 0; r < numRowsL; r++) {
            const auto* rowL = L[indexL[r]];
            const auto* rowR = R[indexR[r]];

            // Compare the rows element by element
            for (int c = 0; c < numColsL; c++) {
                if (rowL[c] < rowR[c]) return -1;
                if (rowL[c] > rowR[c]) return 1;
            }
        }

        // Matrices are equal after sorting
        return 0;
    }

    /**
     * @brief Computes a lexicographical comparison of two vectors
     *
     * @tparam T Vector element type
     * @param lhs First vector (as pointer)
     * @param rhs Second vector (as pointer)
     * @param size Size of the vectors
     * @return -1 if lhs < rhs, 1 if lhs > rhs, 0 if equal
     */
    template<typename T>
    int cmp(const T* lhs, const T* rhs, size_type size) {
        for (size_type i = 0; i < size; ++i) {
            if (lhs[i] < rhs[i]) return -1;
            if (lhs[i] > rhs[i]) return 1;
        }
        return 0;
    }

    //---------------------------------------------------------------------
    // Matrix Statistics Methods
    //---------------------------------------------------------------------

    /**
     * @brief Computes the sum of all elements in a matrix
     *
     * @tparam T Matrix element type (must support addition)
     * @param M Input matrix
     * @return Sum of all matrix elements
     */
    template <typename T>
        requires requires(T a, T b) { a + b; }
    T sum(const mz::Matrix<T>& M) noexcept {
        T result = T(0);

        for (size_type r = 0; r < M.nrows(); r++) {
            auto row = M[r];
            for (size_type c = 0; c < M.ncols(); c++) {
                result += row[c];
            }
        }

        return result;
    }

    /**
     * @brief Computes the product of all elements in a matrix
     *
     * @tparam T Matrix element type (must support multiplication)
     * @param M Input matrix
     * @return Product of all matrix elements
     */
    template <typename T>
        requires requires(T a, T b) { a* b; }
    T prod(const mz::Matrix<T>& M) noexcept {
        if (M.nrows() == 0 || M.ncols() == 0) {
            return T(1); // Empty product is 1 by convention
        }

        T result = T(1);

        for (size_type r = 0; r < M.nrows(); r++) {
            auto row = M[r];
            for (size_type c = 0; c < M.ncols(); c++) {
                result *= row[c];
            }
        }

        return result;
    }
}

#endif // ZMAT_HEADER_FILE
#endif // ZMAT_METHODS2_FILE
