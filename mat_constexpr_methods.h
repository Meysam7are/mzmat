/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_CONSTEXPR_METHODS_FILE
#define ZMAT_CONSTEXPR_METHODS_FILE

public:


    //---------------------------------------------------------------------
    // Dimension accessors
    //---------------------------------------------------------------------

    /**
     * @brief Gets the number of rows as a long long
     * @return Number of rows
     */
    constexpr long long nrowLL() const noexcept { return static_cast<long long>(m_nRow); }

    /**
     * @brief Gets the number of columns as a long long
     * @return Number of columns
     */
    constexpr long long ncolLL() const noexcept { return static_cast<long long>(m_nCol); }

    /**
     * @brief Gets the row length (stride) as a long long
     *
     * This may differ from the number of columns in view matrices.
     *
     * @return Row stride (in elements)
     */
    constexpr long long lenrowLL() const noexcept { return static_cast<long long>(m_rLen); }

    /**
     * @brief Gets a pointer to the raw data
     * @return Pointer to the first element
     */
    constexpr pointer data() noexcept { return m_data; }

    /**
     * @brief Gets a const pointer to the raw data
     * @return Const pointer to the first element
     */
    constexpr const_pointer data() const noexcept { return m_data; }

    /**
     * @brief Gets the storage capacity in elements
     * @return Capacity in elements
     */
    constexpr size_type capacity() const noexcept { return m_cap; }

    /**
     * @brief Gets the number of rows
     * @return Number of rows
     */
    constexpr size_type nrows() const noexcept { return m_nRow; }

    /**
     * @brief Gets the number of columns
     * @return Number of columns
     */
    constexpr size_type ncols() const noexcept { return m_nCol; }

    /**
     * @brief Gets the row stride
     *
     * This is the distance in elements between the start of consecutive rows,
     * which may differ from the number of columns in view matrices.
     *
     * @return Row stride in elements
     */
    constexpr size_type rowlen() const noexcept { return m_rLen; }

    //---------------------------------------------------------------------
    // Comparison operations
    //---------------------------------------------------------------------

    /**
     * @brief Compares two rows of the matrix lexicographically
     *
     * This function compares two rows element by element, returning
     * as soon as a difference is found.
     *
     * @param lhs Index of the first row
     * @param rhs Index of the second row
     * @return Negative if lhs < rhs, positive if lhs > rhs, zero if equal
     */
    constexpr int sign(INDEX_T lhs, INDEX_T rhs) const noexcept {
        // Bounds checking in debug mode
#ifdef _DEBUG
        if (lhs < 0 || lhs >= m_nRow || rhs < 0 || rhs >= m_nRow) {
            return 0; // Invalid indices
        }
#endif

        const_pointer lhsp = data() + lhs * m_rLen;
        const_pointer rhsp = data() + rhs * m_rLen;
        int s = 0;

        // Compare elements until we find a difference or reach the end
        for (size_type i = 0; i < m_nCol; ++i) {
            if ((s = cmp(*lhsp++, *rhsp++)) != 0) {
                return s;
            }
        }

        return 0; // Equal rows
    }

    /**
     * @brief Lexicographically compares two rows, with row indices as tiebreaker
     *
     * First compares the row contents, then if they're equal,
     * compares the row indices themselves.
     *
     * @param lhs Index of the first row
     * @param rhs Index of the second row
     * @return Negative if lhs < rhs, positive if lhs > rhs, zero if equal
     */
    constexpr int lexcmp(INDEX_T lhs, INDEX_T rhs) const noexcept {
        int s = sign(lhs, rhs);
        return s != 0 ? s : mz::compare(lhs, rhs);
    }

    /**
     * @brief Tests if the first row is lexicographically less than or equal to the second
     *
     * First compares the row contents, then if they're equal,
     * compares the row indices themselves.
     *
     * @param lhs Index of the first row
     * @param rhs Index of the second row
     * @return true if lhs ≤ rhs lexicographically
     */
    constexpr bool lexle(INDEX_T lhs, INDEX_T rhs) const noexcept {
        int s = sign(lhs, rhs);
        return (s < 0) || ((s == 0) && (lhs <= rhs));
    }

#endif // ZMAT_CONSTEXPR_METHODS_FILE
#endif // ZMAT_HEADER_FILE
