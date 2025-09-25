/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef MAT_VIEW_METHODS_FILE
#define MAT_VIEW_METHODS_FILE

public:
    /**
     * @brief Creates a view of the matrix with a different element type
     *
     * This function allows reinterpreting the matrix data as a different type.
     * The source and target types must have the same size and alignment requirements.
     * Handles both const and non-const source types appropriately.
     *
     * @tparam Q Target element type
     * @return A matrix view with elements of type Q (preserving constness if T is const)
     */
    template <typename Q>
    auto view_as() {
        static_assert(sizeof(Q) == sizeof(T), "Matrix::view_as: type size mismatch.");
        static_assert(alignof(Q) == alignof(T), "Matrix::view_as: type alignment mismatch.");

        if constexpr (std::is_const_v<T>) {
            // If T is already const, ensure Q is also const
            using ConstQ = std::add_const_t<Q>;
            return Matrix<ConstQ>{
                m_nRow, m_nCol, m_rLen, m_cap,
                    reinterpret_cast<ConstQ*>(m_data),
                    std::reinterpret_pointer_cast<ConstQ>(s_Ptr)
            };
        }
        else {
            // T is non-const, can cast to Q directly
            return Matrix<Q>{
                m_nRow, m_nCol, m_rLen, m_cap,
                    reinterpret_cast<Q*>(m_data),
                    std::reinterpret_pointer_cast<Q>(s_Ptr)
            };
        }
    }

    /**
     * @brief Creates a constant view of the matrix with a different element type
     *
     * @tparam Q Target element type
     * @return A constant matrix view with elements of type Q
     */
    template <typename Q>
    auto view_as() const {
        return Matrix<std::add_const_t<Q>>{
            m_nRow, m_nCol, m_rLen, m_cap,
                reinterpret_cast<std::add_const_t<Q>*>(m_data),
                std::reinterpret_pointer_cast<std::add_const_t<Q>>(s_Ptr)
        };
    }
    /**
     * @brief Creates a view of a subset of columns
     *
     * @param FirstColumn Index of the first column to include
     * @param Count Number of columns to include (-1 means all remaining)
     * @return A matrix view of the selected columns
     */
    constexpr Matrix column_view(INDEX_T FirstColumn, INDEX_T Count = -1) noexcept {
        long long first = static_cast<long long>(FirstColumn);
        long long count = static_cast<long long>(Count);
        long long ncols = static_cast<long long>(m_nCol);

        // Adjust count if necessary
        count = (count != -1) ? count : ncols - first;

        // Bound check and adjust
        if (first < 0) {
            count += first; // Reduce count by negative offset
            first = 0;
        }

        // Ensure we don't exceed matrix bounds
        count = std::min(count, ncols - first);
        count = std::max(0LL, count); // Ensure non-negative count

        return Matrix{ m_nRow, static_cast<size_type>(count), m_rLen, m_cap,
                   m_data + first, s_Ptr };
    }

    /**
     * @brief Creates a constant view of a subset of columns
     *
     * @param FirstColumn Index of the first column to include
     * @param Count Number of columns to include (-1 means all remaining)
     * @return A constant matrix view of the selected columns
     */
    constexpr Matrix<T const> column_view(INDEX_T FirstColumn, INDEX_T Count = -1) const noexcept {
        long long first = static_cast<long long>(FirstColumn);
        long long count = static_cast<long long>(Count);
        long long ncols = static_cast<long long>(m_nCol);

        // Adjust count if necessary
        count = (count != -1) ? count : ncols - first;

        // Bound check and adjust
        if (first < 0) {
            count += first;
            first = 0;
        }

        // Ensure we don't exceed matrix bounds
        count = std::min(count, ncols - first);
        count = std::max(0LL, count);

        return Matrix<T const>{ m_nRow, static_cast<size_type>(count), m_rLen, m_cap,
            static_cast<T const*>(m_data + first),
            std::reinterpret_pointer_cast<T const>(s_Ptr) };
    }

    /**
     * @brief Creates a view of the first N columns
     *
     * @param Count Number of columns to include
     * @return A matrix view of the first Count columns
     */
    constexpr Matrix column_head_view(INDEX_T Count) noexcept {
        return column_view(0, Count);
    }

    /**
     * @brief Creates a view of the last N columns
     *
     * @param Count Number of columns to include
     * @return A matrix view of the last Count columns
     */
    constexpr Matrix column_tail_view(INDEX_T Count) noexcept {
        return column_view(std::max(0, m_nCol - Count), Count);
    }

    /**
     * @brief Creates a constant view of the first N columns
     *
     * @param Count Number of columns to include
     * @return A constant matrix view of the first Count columns
     */
    constexpr Matrix<T const> column_head_view(INDEX_T Count) const noexcept {
        return column_view(0, Count);
    }

    /**
     * @brief Creates a constant view of the last N columns
     *
     * @param Count Number of columns to include
     * @return A constant matrix view of the last Count columns
     */
    constexpr Matrix<T const> column_tail_view(INDEX_T Count) const noexcept {
        return column_view(std::max(0, m_nCol - Count), Count);
    }

    /**
     * @brief Creates a view of a subset of rows
     *
     * @param FirstRow Index of the first row to include
     * @param Count Number of rows to include (-1 means all remaining)
     * @return A matrix view of the selected rows
     */
    constexpr Matrix row_view(INDEX_T FirstRow, INDEX_T Count = -1) noexcept {
        long long first = static_cast<long long>(FirstRow);
        long long count = static_cast<long long>(Count);
        long long nrows = static_cast<long long>(m_nRow);

        // Adjust count if necessary
        count = (count != -1) ? count : nrows - first;

        // Bound check and adjust
        if (first < 0) {
            count += first;
            first = 0;
        }

        // Ensure we don't exceed matrix bounds
        count = std::min(count, nrows - first);
        count = std::max(0LL, count);

        return Matrix{ static_cast<size_type>(count), m_nCol, m_rLen, m_cap,
                   m_data + (first * m_rLen), s_Ptr };
    }

    /**
     * @brief Creates a constant view of a subset of rows
     *
     * @param FirstRow Index of the first row to include
     * @param Count Number of rows to include (-1 means all remaining)
     * @return A constant matrix view of the selected rows
     */
    constexpr Matrix<T const> row_view(INDEX_T FirstRow, INDEX_T Count = -1) const noexcept {
        long long first = static_cast<long long>(FirstRow);
        long long count = static_cast<long long>(Count);
        long long nrows = static_cast<long long>(m_nRow);

        // Adjust count if necessary
        count = (count != -1) ? count : nrows - first;

        // Bound check and adjust
        if (first < 0) {
            count += first;
            first = 0;
        }

        // Ensure we don't exceed matrix bounds
        count = std::min(count, nrows - first);
        count = std::max(0LL, count);

        return Matrix<T const>{ static_cast<size_type>(count), m_nCol, m_rLen, m_cap,
            static_cast<T const*>(m_data + (first * m_rLen)),
            std::reinterpret_pointer_cast<T const>(s_Ptr) };
    }

    /**
     * @brief Creates a view of the first N rows
     *
     * @param Count Number of rows to include
     * @return A matrix view of the first Count rows
     */
    constexpr Matrix row_head_view(INDEX_T Count) noexcept {
        return row_view(0, Count);
    }

    /**
     * @brief Creates a view of the last N rows
     *
     * @param Count Number of rows to include
     * @return A matrix view of the last Count rows
     */
    constexpr Matrix row_tail_view(INDEX_T Count) noexcept {
        return row_view(std::max(0, m_nRow - Count), Count);
    }

    /**
     * @brief Creates a constant view of the first N rows
     *
     * @param Count Number of rows to include
     * @return A constant matrix view of the first Count rows
     */
    constexpr Matrix<T const> row_head_view(INDEX_T Count) const noexcept {
        return row_view(0, Count);
    }

    /**
     * @brief Creates a constant view of the last N rows
     *
     * @param Count Number of rows to include
     * @return A constant matrix view of the last Count rows
     */
    constexpr Matrix<T const> row_tail_view(INDEX_T Count) const noexcept {
        return row_view(std::max(0, m_nRow - Count), Count);
    }

    /**
     * @brief Creates a view of the entire matrix
     *
     * @return A matrix view with the same data
     */
    constexpr Matrix view() noexcept {
        return column_view(0, m_nCol);
    }

    /**
     * @brief Creates a constant view of the entire matrix
     *
     * @return A constant matrix view with the same data
     */
    constexpr Matrix<T const> view() const noexcept {
        return column_view(0, m_nCol);
    }

    /**
     * @brief Creates a new matrix by selecting rows based on an index sequence
     *
     * @tparam Seq Type of the index sequence container
     * @param it Sequence of row indices to select
     * @return A new matrix containing the selected rows
     * @throws Throws if any index is out of range
     */
    template<IntegralSequence Seq>
    Matrix operator[] (Seq const& it) const {
        Matrix res;
        size_type nI = it.size();

        if (nI == 0) {
            return res;
        }

        res.resize(nI, m_nCol);
        pointer dst = res.data();

        for (size_type i = 0; i < nI; i++) {
            size_type r = it[i];
            if (r >= 0 && r < m_nRow) {
                const_pointer src = operator[](r);
                if constexpr (std::is_trivially_copyable_v<T>) {
                    std::memcpy(dst, src, sizeof(T) * m_nCol);
                    dst += m_nCol;
                }
                else {
                    for (size_type c = 0; c < m_nCol; ++c) {
                        dst[c] = src[c];
                    }
                    dst += m_nCol;
                }
            }
            else {
                throw std::invalid_argument("Matrix::[integral_sequence] index out of bounds.");
            }
        }

        return res;
    }

    /**
     * @brief Creates a new matrix by selecting rows based on a boolean mask
     *
     * @tparam Seq Type of the boolean sequence container
     * @param it Boolean mask indicating which rows to select
     * @return A new matrix containing the selected rows
     * @throws Throws if the mask size doesn't match the number of rows
     */
    template <BooleanSequence Seq>
    Matrix operator[](Seq const& it) const {
        if (it.size() != m_nRow) {
            throw std::invalid_argument("Matrix::[boolean_sequence] mask size must match number of rows.");
        }

        // First count how many rows we'll need
        size_type nI = 0;
        for (size_type i = 0; i < m_nRow; i++) {
            if (it[i]) nI++;
        }

        Matrix res(nI, m_nCol);

        if (nI > 0) {
            pointer dst = res.data();
            for (size_type i = 0; i < m_nRow; i++) {
                if (it[i]) {
                    const_pointer src = operator[](i);
                    if constexpr (std::is_trivially_copyable_v<T>) {
                        std::memcpy(dst, src, sizeof(T) * m_nCol);
                        dst += m_nCol;
                    }
                    else {
                        for (size_type c = 0; c < m_nCol; ++c) {
                            dst[c] = src[c];
                        }
                        dst += m_nCol;
                    }
                }
            }
        }

        return res;
    }

#endif // MAT_VIEW_METHODS_FILE
#endif // ZMAT_HEADER_FILE