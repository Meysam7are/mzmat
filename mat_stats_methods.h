/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */


#ifdef ZMAT_HEADER_FILE
#ifndef MAT_STATS_METHODS_FILE
#define MAT_STATS_METHODS_FILE

public:
    //---------------------------------------------------------------------
    // Row-wise Logical Operations
    //---------------------------------------------------------------------

    /**
     * @brief Checks if any element in a row evaluates to true
     *
     * Tests whether any element in the specified row evaluates to true
     * when converted to bool.
     *
     * @param row Index of the row to check
     * @return true if any element in the row is true, false otherwise
     * @throws std::out_of_range if row index is out of bounds
     */
    bool any(size_type row) const noexcept requires requires (T x) { static_cast<bool>(x); }
    {
#ifdef _DEBUG
        if (row < 0 || row >= m_nRow) {
            return false; // Return false for invalid indices in debug mode
        }
#endif

        const_pointer p = operator[](row);
        for (size_type c = 0; c < m_nCol; c++) {
            if (static_cast<bool>(p[c])) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Checks if all elements in a row evaluate to true
     *
     * Tests whether all elements in the specified row evaluate to true
     * when converted to bool.
     *
     * @param row Index of the row to check
     * @return true if all elements in the row are true, false otherwise
     * @throws std::out_of_range if row index is out of bounds
     */
    bool all(size_type row) const noexcept requires requires (T x) { static_cast<bool>(x); }
    {
#ifdef _DEBUG
        if (row < 0 || row >= m_nRow) {
            return true; // Return true for invalid indices in debug mode (vacuously true)
        }
#endif

        const_pointer p = operator[](row);
        for (size_type c = 0; c < m_nCol; c++) {
            if (!static_cast<bool>(p[c])) {
                return false;
            }
        }
        return true;
    }

    /**
     * @brief Checks if any element in the entire matrix evaluates to true
     *
     * @return true if any element in the matrix is true, false otherwise
     */
    bool any() const noexcept requires requires (T x) { static_cast<bool>(x); }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            if (any(r)) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Checks if all elements in the entire matrix evaluate to true
     *
     * @return true if all elements in the matrix are true, false otherwise
     */
    bool all() const noexcept requires requires (T x) { static_cast<bool>(x); }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            if (!all(r)) {
                return false;
            }
        }
        return true;
    }

    //---------------------------------------------------------------------
    // Element-wise Math Operations
    //---------------------------------------------------------------------

    /**
     * @brief Replaces each element with its absolute value in-place
     *
     * Requires that the element type has an abs() function that can be applied to it.
     */
    void make_abs() noexcept requires requires (T x) { x = abs(x); }
    {
        for (size_type r = 0; r < m_nRow; r++) {
            pointer row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                row[c] = std::abs(row[c]);
            }
        }
    }

    /**
     * @brief Creates a new matrix with absolute values of all elements
     *
     * @return A new matrix with absolute values
     */
    Matrix abs() const noexcept requires requires (T x) { x = abs(x); }
    {
        Matrix result(m_nRow, m_nCol);
        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer src = operator[](r);
            pointer dst = result[r];
            for (size_type c = 0; c < m_nCol; c++) {
                dst[c] = std::abs(src[c]);
            }
        }
        return result;
    }

    //---------------------------------------------------------------------
    // Matrix Transformations
    //---------------------------------------------------------------------

    /**
     * @brief Flattens the matrix into a vector
     *
     * Creates a vector containing all elements of the matrix in row-major order.
     *
     * @return Vector containing all matrix elements
     */
    mz::Vector<T> flatten() const
    {
        size_type total_size = m_nRow * m_nCol;
        mz::Vector<T> result(total_size);

        if (total_size == 0) {
            return result;
        }

        T* dest = result.data();

        if (m_rLen == m_nCol && std::is_trivially_copyable_v<T>) {
            // Fast path for contiguous memory
            std::memcpy(dest, data(), total_size * sizeof(T));
        }
        else {
            // Copy row by row for non-contiguous memory
            for (size_type r = 0; r < m_nRow; r++) {
                const_pointer row = operator[](r);
                for (size_type c = 0; c < m_nCol; c++) {
                    *dest++ = row[c];
                }
            }
        }

        return result;
    }

    /**
     * @brief Transposes the matrix
     *
     * Creates a new matrix that is the transpose of this matrix
     * (rows become columns and columns become rows).
     *
     * @return Transposed matrix
     */
    Matrix transpose() const noexcept
    {
        Matrix result(m_nCol, m_nRow);

        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer src_row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                // Set result[c][r] = (*this)[r][c]
                result(c, r) = src_row[c];
            }
        }

        return result;
    }

    /**
     * @brief Alias for transpose()
     *
     * @return Transposed matrix
     */
    Matrix tr() const noexcept
    {
        return transpose();
    }

    //---------------------------------------------------------------------
    // Aggregation Operations
    //---------------------------------------------------------------------

    /**
     * @brief Computes the sum of all elements in the matrix
     *
     * @return Sum of all elements
     */
    T sum() const noexcept requires requires (T x, T y) { x += y; }
    {
        T result = T(0);
        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                result += row[c];
            }
        }
        return result;
    }

    /**
     * @brief Computes the sum of each row, returning a column vector
     *
     * @return Matrix of size (m_nRow, 1) containing row sums
     */
    Matrix sumrow() const noexcept requires requires (T x, T y) { x += y; }
    {
        Matrix result(m_nRow, 1);
        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer src_row = operator[](r);
            T sum = T(0);
            for (size_type c = 0; c < m_nCol; c++) {
                sum += src_row[c];
            }
            result(r, 0) = sum;
        }
        return result;
    }

    /**
     * @brief Computes the sum of each column, returning a row vector
     *
     * @return Matrix of size (1, m_nCol) containing column sums
     */
    Matrix sumcol() const noexcept requires requires (T x, T y) { x += y; }
    {
        Matrix result(1, m_nCol);
        pointer dst_row = result[0];

        // Initialize with zeros
        std::fill_n(dst_row, m_nCol, T(0));

        // Add each row's contribution
        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer src_row = operator[](r);
            for (size_type c = 0; c < m_nCol; c++) {
                dst_row[c] += src_row[c];
            }
        }

        return result;
    }

    /**
     * @brief Alias for sumcol() for backward compatibility
     *
     * @return Matrix of size (1, m_nCol) containing column sums
     */
    Matrix sumrows() const noexcept requires requires (T x, T y) { x += y; }
    {
        return sumcol();
    }

    /**
     * @brief Computes the mean of all elements in the matrix
     *
     * @return Mean value of all elements
     * @throws std::domain_error if the matrix is empty
     */
    T mean() const requires requires (T x, T y) { x += y; x /= double(1); }
    {
        if (m_nRow == 0 || m_nCol == 0) {
            throw std::domain_error("Cannot compute mean of empty matrix");
        }

        T total_sum = sum();
        return total_sum / static_cast<double>(m_nRow * m_nCol);
    }

    /**
     * @brief Computes the mean of each row, returning a column vector
     *
     * @return Matrix of size (m_nRow, 1) containing row means
     */
    Matrix meanrow() const requires requires (T x, T y) { x += y; x /= double(1); }
    {
        if (m_nCol == 0) {
            throw std::domain_error("Cannot compute row means with zero columns");
        }

        Matrix result(m_nRow, 1);
        double col_count = static_cast<double>(m_nCol);

        for (size_type r = 0; r < m_nRow; r++) {
            const_pointer src_row = operator[](r);
            T sum = T(0);
            for (size_type c = 0; c < m_nCol; c++) {
                sum += src_row[c];
            }
            result(r, 0) = sum / col_count;
        }

        return result;
    }

    /**
     * @brief Computes the mean of each column, returning a row vector
     *
     * @return Matrix of size (1, m_nCol) containing column means
     */
    Matrix meancol() const requires requires (T x, T y) { x += y; x /= double(1); }
    {
        if (m_nRow == 0) {
            throw std::domain_error("Cannot compute column means with zero rows");
        }

        Matrix sums = sumcol();
        double row_count = static_cast<double>(m_nRow);

        for (size_type c = 0; c < m_nCol; c++) {
            sums(0, c) /= row_count;
        }

        return sums;
    }

#endif // MAT_STATS_METHODS_FILE
#endif // ZMAT_HEADER_FILE
