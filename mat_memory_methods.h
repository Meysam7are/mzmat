/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */


#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_MEMORY_MANAGEMENT_FILE
#define ZMAT_MEMORY_MANAGEMENT_FILE

public:
    /**
     * @brief Reserves memory for the matrix without changing its dimensions
     *
     * Increases the capacity of the matrix if the requested capacity is larger
     * than the current capacity. Optionally preserves existing data.
     *
     * @param Capacity Requested capacity in elements
     * @param KeepExistingData If true, copies existing data to the new allocation
     * @return True if capacity was changed, false otherwise
     * @throws std::domain_error If matrix is shared or is a non-contiguous view
     */
    bool reserve(INDEX_T Capacity, bool KeepExistingData)
    {
        if (shared() || m_rLen != m_nCol) {
            throw std::domain_error("Matrix::reserve illegal for shared matrix or non-contiguous view");
        }

        long long currentCapacity = static_cast<long long>(m_cap);
        long long newCapacity = static_cast<long long>(Capacity);

        if (currentCapacity < newCapacity)
        {
            // Calculate a growth factor - use the new capacity plus the current capacity
            // This provides amortized O(1) growth similar to std::vector
            newCapacity = std::max(newCapacity, currentCapacity + newCapacity);

            Matrix temp{ m_nRow, m_nCol, newCapacity };

            if (KeepExistingData && m_data != nullptr)
            {
                temp.copy_data_from(*this);
            }

            swap_data(temp);
            return true;
        }

        return false;
    }

    /**
     * @brief Reserves memory for a specific number of rows
     *
     * @param NumRows Target number of rows
     * @param KeepExistingData If true, preserves existing data
     * @return True if capacity was changed, false otherwise
     */
    bool r_reserve(INDEX_T NumRows, bool KeepExistingData) {
        return reserve(lenrowLL() * NumRows, KeepExistingData);
    }

    /**
     * @brief Resizes the number of rows, potentially reserving more memory
     *
     * @param NumRows New number of rows
     * @param KeepExistingData If true, preserves existing data
     * @return True if capacity was changed, false otherwise
     */
    bool r_resize(INDEX_T NumRows, bool KeepExistingData)
    {
        bool updated = r_reserve(NumRows, KeepExistingData);
        m_nRow = static_cast<size_type>(NumRows);
        return updated;
    }

    /**
     * @brief Extends the matrix by adding new rows
     *
     * @param NumRows Number of rows to add
     * @return Pointer to the first added row, or nullptr if no rows were added
     * @throws std::runtime_error If numeric overflow would occur
     */
    pointer r_extend(INDEX_T NumRows)
    {
        long long currentRows = static_cast<long long>(m_nRow);
        long long additionalRows = static_cast<long long>(NumRows);

        if (additionalRows <= 0) {
            return nullptr;
        }

        long long totalRows = currentRows + additionalRows;

        if (totalRows <= currentRows) { // Check for overflow
            throw std::runtime_error("Matrix::r_extend: NumRows overflow");
        }

        r_reserve(static_cast<INDEX_T>(totalRows), true);
        pointer result = operator[](m_nRow);
        m_nRow = static_cast<size_type>(totalRows);
        return result;
    }

    /**
     * @brief Resizes the matrix to new dimensions
     *
     * Changes the number of rows and columns. If the dimensions change,
     * existing data is not preserved.
     *
     * @param NumRows New number of rows
     * @param NumCols New number of columns
     * @throws std::domain_error If matrix is shared
     */
    void resize(INDEX_T NumRows, INDEX_T NumCols)
    {
        if (m_nRow != NumRows || m_nCol != NumCols) {
            if (shared()) {
                throw std::domain_error("Matrix::resize illegal for shared matrix");
            }

            reserve(mz::multiply_as_ll(NumRows, NumCols), false);
            m_nRow = static_cast<size_type>(NumRows);
            m_nCol = static_cast<size_type>(NumCols);
            m_rLen = m_nCol;
        }
    }

    /**
     * @brief Removes the last row
     *
     * @throws std::domain_error If matrix is shared or empty
     */
    void r_pop() {
        if (shared()) {
            throw std::domain_error("Matrix::r_pop: cannot pop from shared matrix");
        }

        if (m_nRow <= 0) {
            throw std::domain_error("Matrix::r_pop: cannot pop from empty matrix");
        }

        --m_nRow;
    }

    /**
     * @brief Adds a new row at the end of the matrix
     *
     * @return Index of the newly added row
     */
    size_type r_push() {
        size_type index = m_nRow;
        r_resize(index + 1, true);
        return index;
    }

    /**
     * @brief Clears the matrix (sets dimensions to zero)
     */
    void clear() {
        resize(0, 0);
    }

    /**
     * @brief Frees all memory and resets the matrix
     */
    void clean() {
        clear();
        swap(*this, Matrix());
    }

    /**
     * @brief Reduces capacity to match current usage
     *
     * @throws std::domain_error If matrix is shared
     */
    void squeeze() {
        size_type minCapacity = m_nRow * m_rLen;
        if (minCapacity < m_cap) {
            if (shared()) {
                throw std::domain_error("Matrix::squeeze: illegal for shared matrix");
            }

            Matrix temp(*this);  // Creates a copy with exact dimensions
            swap_data(temp);
        }
    }

    /**
     * @brief Adds multiple empty rows to the matrix
     *
     * @param NumRows Number of rows to add
     * @return True if expansion caused reallocation, false otherwise
     * @throws std::domain_error If matrix is shared
     */
    bool expand_rows_by(INDEX_T NumRows) {
        if (NumRows <= 0) {
            return false;
        }

        if (shared()) {
            throw std::domain_error("Matrix::expand_rows_by: illegal for shared matrix");
        }

        size_type additionalRows = static_cast<size_type>(NumRows);
        bool updated = r_reserve(m_nRow + additionalRows, true);
        m_nRow += additionalRows;

        return updated;
    }

    /**
     * @brief Appends all rows from another matrix
     *
     * @param source Source matrix to append rows from
     * @return True if append caused reallocation, false otherwise
     * @throws std::invalid_argument If matrices have different column counts
     * @throws std::domain_error If destination matrix is shared
     */
    template <typename U = T>
    bool r_append(const Matrix<U>& source) {
        if (source.ncols() != m_nCol) {
            throw std::invalid_argument("Matrix::r_append: matrices must have same column count");
        }

        if (shared()) {
            throw std::domain_error("Matrix::r_append: illegal for shared destination");
        }

        if (source.nrows() == 0) {
            return false;
        }

        size_type originalRows = m_nRow;
        size_type sourceRows = source.nrows();

        bool copied = expand_rows_by(sourceRows);

        // Verify that the rows were actually added
        if (m_nRow != originalRows + sourceRows) {
            throw std::runtime_error("Matrix::r_append: expand_rows_by failed");
        }

        // Copy data from source to destination, row by row
        for (size_type r = 0; r < sourceRows; r++) {
            pointer destRow = operator[](originalRows + r);
            const auto srcRow = source[r];

            for (size_type c = 0; c < m_nCol; c++) {
                destRow[c] = static_cast<T>(srcRow[c]);
            }
        }

        return copied;
    }

#endif // ZMAT_MEMORY_MANAGEMENT_FILE
#endif // ZMAT_HEADER_FILE