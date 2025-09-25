/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef MAT_LINALG_METHODS_FILE
#define MAT_LINALG_METHODS_FILE

public:
    //---------------------------------------------------------------------
    // Scalar Assignment Operators
    //---------------------------------------------------------------------

    /**
     * @brief Assigns a scalar value to all elements in the matrix
     *
     * Sets every element in the matrix to the same value.
     *
     * @param x The value to assign to all elements
     * @return Reference to this matrix
     */
    Matrix& operator = (T const& x) noexcept requires requires (T x, T const y) { x = y; }
    {
        size_type nR = m_nRow;
        size_type nC = m_nCol;

        // Optimize for contiguous data if possible
        if (m_rLen == m_nCol && std::is_trivially_copyable_v<T>) {
            std::fill_n(data(), nR * nC, x);
        }
        else {
            // Process row by row for non-contiguous data
            for (size_type r = 0; r < nR; r++) {
                pointer dest = operator[](r);
                std::fill_n(dest, nC, x);
            }
        }
        return *this;
    }

    /**
     * @brief Adds a scalar value to all elements in the matrix
     *
     * @param x The value to add to all elements
     * @return Reference to this matrix
     */
    Matrix& operator +=(T const& x) noexcept requires requires (T x, T const y) { x += y; }
    {
        size_type nR = m_nRow;
        size_type nC = m_nCol;

        for (size_type r = 0; r < nR; r++) {
            pointer dest = operator[](r);
            for (size_type c = 0; c < nC; c++) {
                dest[c] += x;
            }
        }
        return *this;
    }

    /**
     * @brief Subtracts a scalar value from all elements in the matrix
     *
     * @param x The value to subtract from all elements
     * @return Reference to this matrix
     */
    Matrix& operator -=(T const& x) noexcept requires requires (T x, T const y) { x -= y; }
    {
        size_type nR = m_nRow;
        size_type nC = m_nCol;

        for (size_type r = 0; r < nR; r++) {
            pointer dest = operator[](r);
            for (size_type c = 0; c < nC; c++) {
                dest[c] -= x;
            }
        }
        return *this;
    }

    /**
     * @brief Multiplies all elements in the matrix by a scalar value
     *
     * @param x The value to multiply all elements by
     * @return Reference to this matrix
     */
    Matrix& operator *=(T const& x) noexcept requires requires (T x, T const y) { x *= y; }
    {
        size_type nR = m_nRow;
        size_type nC = m_nCol;

        for (size_type r = 0; r < nR; r++) {
            pointer dest = operator[](r);
            for (size_type c = 0; c < nC; c++) {
                dest[c] *= x;
            }
        }
        return *this;
    }

    /**
     * @brief Divides all elements in the matrix by a scalar value
     *
     * @param x The divisor for all elements
     * @return Reference to this matrix
     */
    Matrix& operator /=(T const& x) noexcept requires requires (T x, T const y) { x /= y; }
    {
        size_type nR = m_nRow;
        size_type nC = m_nCol;

        for (size_type r = 0; r < nR; r++) {
            pointer dest = operator[](r);
            for (size_type c = 0; c < nC; c++) {
                dest[c] /= x;
            }
        }
        return *this;
    }

    //---------------------------------------------------------------------
    // Bitwise Scalar Operators
    //---------------------------------------------------------------------

    /**
     * @brief Performs bitwise AND with a scalar on all elements
     *
     * @param x The value to AND with all elements
     * @return Reference to this matrix
     */
    Matrix& operator &= (T const& x) noexcept requires requires(T x, T const y) { x &= y; }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            pointer row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                row[c] &= x;
            }
        }
        return *this;
    }

    /**
     * @brief Performs bitwise OR with a scalar on all elements
     *
     * @param x The value to OR with all elements
     * @return Reference to this matrix
     */
    Matrix& operator |= (T const& x) noexcept requires requires(T x, T const y) { x |= y; }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            pointer row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                row[c] |= x;
            }
        }
        return *this;
    }

    /**
     * @brief Performs bitwise XOR with a scalar on all elements
     *
     * @param x The value to XOR with all elements
     * @return Reference to this matrix
     */
    Matrix& operator ^= (T const& x) noexcept requires requires(T x, T const y) { x ^= y; }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            pointer row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                row[c] ^= x;
            }
        }
        return *this;
    }

    //---------------------------------------------------------------------
    // Unary Operators
    //---------------------------------------------------------------------

    /**
     * @brief Creates a new matrix with all elements bitwise complemented
     *
     * @return A new matrix with complemented elements
     */
    Matrix operator ~ () const noexcept requires requires(T x, T const y) { x = ~y; }
    {
        Matrix res(m_nRow, m_nCol);
        for (size_type r = 0; r < m_nRow; r++) {
            pointer drow = res[r];
            const_pointer srow = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                drow[c] = ~srow[c];
            }
        }
        return res;
    }

    /**
     * @brief Creates a new matrix with all elements negated
     *
     * @return A new matrix with negated elements
     */
    Matrix operator - () const noexcept requires requires(T x, T const y) { x = -y; }
    {
        Matrix res(m_nRow, m_nCol);
        for (size_type r = 0; r < m_nRow; r++) {
            pointer drow = res[r];
            const_pointer srow = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                drow[c] = -srow[c];
            }
        }
        return res;
    }

    //---------------------------------------------------------------------
    // Matrix-Matrix Operations
    //---------------------------------------------------------------------

    /**
     * @brief Element-wise addition with another matrix
     *
     * Adds corresponding elements from another matrix to this one.
     *
     * @tparam U Type of elements in the other matrix
     * @param rhs The matrix to add
     * @return Reference to this matrix
     * @throws std::invalid_argument if matrix dimensions don't match
     */
    template <typename U>
        requires requires (T x, U y) { x += y; }
    Matrix& operator +=(Matrix<U> const& rhs)
    {
        if (m_nRow != rhs.nrows() || m_nCol != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("mz::Matrix::operator+= dimension mismatch: ({},{}) != ({},{})",
                    m_nRow, m_nCol, rhs.nrows(), rhs.ncols()));
        }

        using const_source = typename Matrix<U>::const_pointer;

        for (size_type r = 0; r < m_nRow; r++) {
            const_source src = rhs[r];
            pointer dest = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                dest[c] += src[c];
            }
        }
        return *this;
    }

    /**
     * @brief Element-wise subtraction with another matrix
     *
     * Subtracts corresponding elements from another matrix from this one.
     *
     * @tparam U Type of elements in the other matrix
     * @param rhs The matrix to subtract
     * @return Reference to this matrix
     * @throws std::invalid_argument if matrix dimensions don't match
     */
    template <typename U>
        requires requires (T x, U y) { x -= y; }
    Matrix& operator -=(Matrix<U> const& rhs)
    {
        if (m_nRow != rhs.nrows() || m_nCol != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("mz::Matrix::operator-= dimension mismatch: ({},{}) != ({},{})",
                    m_nRow, m_nCol, rhs.nrows(), rhs.ncols()));
        }

        using const_source = typename Matrix<U>::const_pointer;

        for (size_type r = 0; r < m_nRow; r++) {
            const_source src = rhs[r];
            pointer dest = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                dest[c] -= src[c];
            }
        }

        return *this;
    }

    /**
     * @brief Element-wise multiplication with another matrix
     *
     * Multiplies corresponding elements from another matrix with this one.
     *
     * @tparam U Type of elements in the other matrix
     * @param rhs The matrix to multiply with
     * @return Reference to this matrix
     * @throws std::invalid_argument if matrix dimensions don't match
     */
    template <typename U>
        requires requires (T x, U y) { x *= y; }
    Matrix& operator *=(Matrix<U> const& rhs)
    {
        if (m_nRow != rhs.nrows() || m_nCol != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("mz::Matrix::operator*= dimension mismatch: ({},{}) != ({},{})",
                    m_nRow, m_nCol, rhs.nrows(), rhs.ncols()));
        }

        using const_source = typename Matrix<U>::const_pointer;

        for (size_type r = 0; r < m_nRow; r++) {
            const_source src = rhs[r];
            pointer dest = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                dest[c] *= src[c];
            }
        }

        return *this;
    }

    /**
     * @brief Element-wise division with another matrix
     *
     * Divides elements of this matrix by corresponding elements from another matrix.
     *
     * @tparam U Type of elements in the other matrix
     * @param rhs The matrix to divide by
     * @return Reference to this matrix
     * @throws std::invalid_argument if matrix dimensions don't match
     */
    template <typename U>
        requires requires (T x, U y) { x /= y; }
    Matrix& operator /=(Matrix<U> const& rhs)
    {
        if (m_nRow != rhs.nrows() || m_nCol != rhs.ncols()) {
            throw std::invalid_argument(
                std::format("mz::Matrix::operator/= dimension mismatch: ({},{}) != ({},{})",
                    m_nRow, m_nCol, rhs.nrows(), rhs.ncols()));
        }

        using const_source = typename Matrix<U>::const_pointer;

        for (size_type r = 0; r < m_nRow; r++) {
            const_source src = rhs[r];
            pointer dest = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                dest[c] /= src[c];
            }
        }

        return *this;
    }

#endif // MAT_LINALG_METHODS_FILE
#endif // ZMAT_HEADER_FILE
