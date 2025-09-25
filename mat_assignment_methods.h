/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef MAT_ASSIGNMENT_FILE
#define MAT_ASSIGNMENT_FILE

public:
    /**
     * @brief Assignment operator with type conversion
     *
     * Resizes this matrix to match the dimensions of the source matrix
     * and copies all elements with type conversion.
     *
     * @tparam U Source element type
     * @param rhs Source matrix
     * @return Reference to this matrix
     */
    template <typename U>
        requires requires (T x, U u) { x = u; }
    Matrix& operator = (const Matrix<U>& rhs) noexcept
    {
        if (static_cast<const void*>(this) != static_cast<const void*>(&rhs)) {
            resize(rhs.nrows(), rhs.ncols());
            copy_data_from(rhs);
        }
        return *this;
    }

    /**
     * @brief Copy assignment operator
     *
     * Resizes this matrix to match the dimensions of the source matrix
     * and copies all elements. Optimizes for trivially copyable types
     * when memory layout allows.
     *
     * @param rhs Source matrix
     * @return Reference to this matrix
     */
    Matrix& operator = (const Matrix& rhs) noexcept {
        if (this != &rhs) {
            resize(rhs.m_nRow, rhs.m_nCol);
            copy_data_from(rhs);
        }
        return *this;
    }

    /**
     * @brief Move assignment operator
     *
     * When possible, transfers ownership of the data from the source matrix.
     * Falls back to copy assignment when matrices are shared.
     *
     * @param rhs Source matrix (will be emptied if ownership is transferred)
     * @return Reference to this matrix
     */
    Matrix& operator = (Matrix&& rhs) noexcept {
        if (this != &rhs) {
            if (!shared() && !rhs.shared()) {
                // Fast path: no shared ownership, can simply swap contents
                swap(*this, rhs);
            }
            else {
                // Slow path: shared ownership, need to copy
                resize(rhs.m_nRow, rhs.m_nCol);
                copy_data_from(rhs);
            }
        }
        return *this;
    }

#endif // MAT_ASSIGNMENT_FILE
#endif // ZMAT_HEADER_FILE