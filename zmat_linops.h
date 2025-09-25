#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_LINOPS_FILE
#define ZMAT_LINOPS_FILE
#pragma once
#include <stdexcept>
#include <format>
#include "Vector.h"
#include "zmat.h"


namespace mz {

    //---------------------------------------------------------------------
    // Matrix-Matrix Operators
    //---------------------------------------------------------------------

    /**
     * @brief Adds two matrices element-wise
     *
     * Creates a new matrix containing the element-wise sum of the input matrices.
     *
     * @tparam T Result matrix element type
     * @tparam U Second matrix element type
     * @param lhs First matrix
     * @param rhs Second matrix
     * @return A new matrix containing element-wise sums
     * @throws std::invalid_argument If matrices have different dimensions
     */
    template <typename T, typename U>
    mz::Matrix<T> operator + (mz::Matrix<T> const& lhs, mz::Matrix<U> const& rhs)
    {
        if (lhs.nrows() != rhs.nrows() || lhs.ncols() != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("Matrix addition dimension mismatch: ({},{}) + ({},{})",
                    lhs.nrows(), lhs.ncols(), rhs.nrows(), rhs.ncols()));
        }

        mz::Matrix<T> result(lhs);
        return result += rhs;
    }

    /**
     * @brief Subtracts two matrices element-wise
     *
     * Creates a new matrix containing the element-wise difference of the input matrices.
     *
     * @tparam T Result matrix element type
     * @tparam U Second matrix element type
     * @param lhs First matrix
     * @param rhs Second matrix
     * @return A new matrix containing element-wise differences
     * @throws std::invalid_argument If matrices have different dimensions
     */
    template <typename T, typename U>
    mz::Matrix<T> operator - (mz::Matrix<T> const& lhs, mz::Matrix<U> const& rhs) {
        if (lhs.nrows() != rhs.nrows() || lhs.ncols() != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("Matrix subtraction dimension mismatch: ({},{}) - ({},{})",
                    lhs.nrows(), lhs.ncols(), rhs.nrows(), rhs.ncols()));
        }

        mz::Matrix<T> result(lhs);
        return result -= rhs;
    }

    //---------------------------------------------------------------------
    // Matrix-Scalar Operators
    //---------------------------------------------------------------------

    /**
     * @brief Divides all elements of a matrix by a scalar value
     *
     * @tparam T Matrix element type
     * @tparam U Scalar type (auto-converted to T)
     * @param matrix Matrix operand
     * @param value Scalar divisor
     * @return A new matrix with all elements divided by the scalar
     */
    template <typename T, typename U>
    mz::Matrix<T> operator / (mz::Matrix<T> const& matrix, U const& value) {
        mz::Matrix<T> result(matrix);
        return result /= static_cast<T>(value);
    }

    /**
     * @brief Multiplies all elements of a matrix by a scalar value
     *
     * @tparam T Matrix element type
     * @tparam U Scalar type (auto-converted to T)
     * @param matrix Matrix operand
     * @param value Scalar multiplier
     * @return A new matrix with all elements multiplied by the scalar
     */
    template <typename T, typename U>
    mz::Matrix<T> operator * (mz::Matrix<T> const& matrix, U const& value) {
        mz::Matrix<T> result(matrix);
        return result *= static_cast<T>(value);
    }

    /**
     * @brief Adds a scalar value to all elements of a matrix
     *
     * @tparam T Matrix element type
     * @tparam U Scalar type (auto-converted to T)
     * @param matrix Matrix operand
     * @param value Scalar value to add
     * @return A new matrix with the scalar added to all elements
     */
    template <typename T, typename U>
    mz::Matrix<T> operator + (mz::Matrix<T> const& matrix, U const& value) {
        mz::Matrix<T> result(matrix);
        return result += static_cast<T>(value);
    }

    /**
     * @brief Subtracts a scalar value from all elements of a matrix
     *
     * @tparam T Matrix element type
     * @tparam U Scalar type (auto-converted to T)
     * @param matrix Matrix operand
     * @param value Scalar value to subtract
     * @return A new matrix with the scalar subtracted from all elements
     */
    template <typename T, typename U>
    mz::Matrix<T> operator - (mz::Matrix<T> const& matrix, U const& value) {
        mz::Matrix<T> result(matrix);
        return result -= static_cast<T>(value);
    }

    /**
     * @brief Subtracts all elements of a matrix from a scalar value
     *
     * Performs the operation: result[i,j] = value - matrix[i,j]
     *
     * @tparam U Scalar type
     * @tparam T Matrix element type
     * @param value Scalar value
     * @param matrix Matrix operand
     * @return A new matrix with elements subtracted from the scalar
     */
    template <typename U, typename T>
    mz::Matrix<T> operator - (U const& value, mz::Matrix<T> const& matrix) {
        using size_type = typename mz::Matrix<T>::size_type;
        using value_type = typename mz::Matrix<T>::value_type;
        using pointer = typename mz::Matrix<T>::pointer;
        using const_pointer = typename mz::Matrix<T>::const_pointer;

        size_type numRows = matrix.nrows();
        size_type numCols = matrix.ncols();
        mz::Matrix<T> result(numRows, numCols);
        value_type val = static_cast<value_type>(value);

        for (size_type r = 0; r < numRows; r++) {
            pointer dstRow = result[r];
            const_pointer srcRow = matrix[r];

            for (size_type c = 0; c < numCols; c++) {
                dstRow[c] = val - srcRow[c];
            }
        }

        return result;
    }

    /**
     * @brief Multiplies all elements of a matrix by a scalar value (commutative)
     *
     * @tparam U Scalar type
     * @tparam T Matrix element type
     * @param value Scalar value
     * @param matrix Matrix operand
     * @return A new matrix with all elements multiplied by the scalar
     */
    template <typename U, typename T>
    mz::Matrix<T> operator * (U const& value, mz::Matrix<T> const& matrix) {
        return matrix * value;
    }

    /**
     * @brief Adds a scalar value to all elements of a matrix (commutative)
     *
     * @tparam U Scalar type
     * @tparam T Matrix element type
     * @param value Scalar value
     * @param matrix Matrix operand
     * @return A new matrix with the scalar added to all elements
     */
    template <typename U, typename T>
    mz::Matrix<T> operator + (U const& value, mz::Matrix<T> const& matrix) {
        return matrix + value;
    }

    //---------------------------------------------------------------------
    // Matrix Multiplication Operators
    //---------------------------------------------------------------------

    /**
     * @brief Performs matrix multiplication (dot product)
     *
     * Computes the matrix product A·B where the number of columns in A
     * must match the number of rows in B.
     *
     * @tparam T Result matrix element type
     * @tparam U First matrix element type
     * @tparam V Second matrix element type
     * @param A First matrix (left operand)
     * @param B Second matrix (right operand)
     * @return The matrix product A·B
     * @throws std::invalid_argument If matrix dimensions are incompatible
     */
    template <typename T, typename U, typename V>
    mz::Matrix<T> dot(mz::Matrix<U> const& A, mz::Matrix<V> const& B) {
        using size_type = typename mz::Matrix<T>::size_type;

        size_type m = A.nrows();
        size_type n = A.ncols();
        size_type p = B.ncols();

        if (n != B.nrows()) {
            throw std::invalid_argument(
                std::format("Matrix multiplication dimension mismatch: ({},{})·({},{})",
                    m, n, B.nrows(), p));
        }

        // Result matrix: m × p
        mz::Matrix<T> result(m, p);

        // Perform matrix multiplication
        for (size_type i = 0; i < m; i++) {
            for (size_type j = 0; j < p; j++) {
                T sum = T(0);
                for (size_type k = 0; k < n; k++) {
                    sum += static_cast<T>(A(i, k) * B(k, j));
                }
                result(i, j) = sum;
            }
        }

        return result;
    }

} // namespace mz

#endif // ZMAT_LINOPS_FILE
#endif // ZMAT_HEADER_FILE
