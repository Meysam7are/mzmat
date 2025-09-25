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
  * @file mat_iterator.h
  * @brief Row and column iterators for Matrix<T> class
  *
  * Provides iterator support for matrix rows (as Spans) and columns (as Slices).
  * The iterators return view objects by value, allowing for safe iteration
  * over matrix slices without memory ownership issues.
  */

#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_ITERATOR_FILE
#define ZMAT_ITERATOR_FILE

protected:
    /**
     * @brief Row iterator class for matrices
     *
     * Derives from MatrixBase to have direct access to matrix data.
     * Provides row-wise access to matrix elements as Span objects.
     */
    class RowIterator : public Base {
    public:
        // Type definitions for iterator requirements
        using value_type = mz::Span<typename Base::value_type>;
        using pointer = value_type*;
        using reference = value_type;
        using const_pointer = value_type const*;
        using const_reference = value_type;
        using difference_type = std::ptrdiff_t;

        /**
         * @brief Construct a row iterator from a const reference to a matrix base
         * @param base Reference to a MatrixBase
         */
        constexpr RowIterator(Base const& base) noexcept
            : Base(base) {
        }

        /**
         * @brief Construct a row iterator from an rvalue reference to a matrix base
         * @param base Rvalue reference to a MatrixBase
         */
        constexpr RowIterator(Base&& base) noexcept
            : Base(std::move(base)) {
        }

        /**
         * @brief Gets a row span by index
         * @param i Row index
         * @return Span view of the row
         */
        constexpr value_type get_value(difference_type i) const noexcept {
            const auto idx = static_cast<long long>(i);
            if (idx >= 0 && idx < this->m_nRow) {
                return value_type(this->m_data + (idx * this->m_rLen), this->m_nCol);
            }
            return value_type(nullptr, 0);
        }



        // Iterator access methods
        constexpr auto begin() noexcept {
            return mz::MutableRandomAccessIteratorInterface<RowIterator>(this, 0);
        }

        constexpr auto end() noexcept {
            return mz::MutableRandomAccessIteratorInterface<RowIterator>(this, this->m_nRow);
        }

        constexpr auto cbegin() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<RowIterator>(this, 0);
        }

        constexpr auto cend() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<RowIterator>(this, this->m_nRow);
        }

        constexpr auto begin() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<RowIterator>(this, 0);
        }

        constexpr auto end() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<RowIterator>(this, this->m_nRow);
        }
    };

    /**
     * @brief Column iterator class for matrices
     *
     * Derives from MatrixBase to have direct access to matrix data.
     * Provides column-wise access to matrix elements as Slice objects.
     */
    class ColumnIterator : public Base {
    public:
        // Type definitions for iterator requirements
        using value_type = mz::Slice<typename Base::value_type>;
        using pointer = value_type*;
        using reference = value_type;
        using const_pointer = value_type const*;
        using const_reference = value_type;
        using difference_type = std::ptrdiff_t;

        /**
         * @brief Construct a column iterator from a const reference to a matrix base
         * @param base Reference to a MatrixBase
         */
        constexpr ColumnIterator(Base const& base) noexcept
            : Base(base) {
        }

        /**
         * @brief Construct a column iterator from an rvalue reference to a matrix base
         * @param base Rvalue reference to a MatrixBase
         */
        constexpr ColumnIterator(Base&& base) noexcept
            : Base(std::move(base)) {
        }

        /**
         * @brief Gets a column slice by index
         * @param i Column index
         * @return Slice view of the column
         */
        constexpr value_type get_value(difference_type i) const noexcept {
            const auto idx = static_cast<long long>(i);
            if (idx >= 0 && idx < this->m_nCol) {
                return value_type(this->m_data + idx, this->m_nRow, this->m_rLen);
            }
            return value_type(nullptr, 0, this->m_rLen);
        }



        // Iterator access methods
        constexpr auto begin() noexcept {
            return mz::MutableRandomAccessIteratorInterface<ColumnIterator>(this, 0);
        }

        constexpr auto end() noexcept {
            return mz::MutableRandomAccessIteratorInterface<ColumnIterator>(this, this->m_nCol);
        }

        constexpr auto cbegin() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<ColumnIterator>(this, 0);
        }

        constexpr auto cend() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<ColumnIterator>(this, this->m_nCol);
        }

        constexpr auto begin() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<ColumnIterator>(this, 0);
        }

        constexpr auto end() const noexcept {
            return mz::ConstRandomAccessIteratorInterface<ColumnIterator>(this, this->m_nCol);
        }
    };

public:
    /**
     * @brief Gets a row iterator for this matrix
     * @return Row iterator with mutable element access
     */
    constexpr RowIterator row_iterator() noexcept {
        return RowIterator(*this);
    }

    /**
     * @brief Gets a column iterator for this matrix
     * @return Column iterator with mutable element access
     */
    constexpr ColumnIterator col_iterator() noexcept {
        return ColumnIterator(*this);
    }

    /**
     * @brief Gets a const row iterator for this matrix
     * @return Row iterator with const element access
     */
    constexpr Matrix<const_value>::RowIterator const_row_iterator() const noexcept {
        // Create a view with const elements
		return view_as<const_value>().row_iterator();
        //return RowIterator(*reinterpret_cast<const MatrixBase<const_value>*>(this));
    }

    /**
     * @brief Gets a const column iterator for this matrix
     * @return Column iterator with const element access
     */
    constexpr Matrix<const_value>::ColumnIterator const_col_iterator() const noexcept {
        // Create a view with const elements
		return view_as<T const>().col_iterator();
        //return ColumnIterator(*reinterpret_cast<const MatrixBase<const_value>*>(this));
    }

    /**
     * @brief Gets a const row iterator for this matrix (const version)
     * @return Row iterator with const element access
     */
    constexpr Matrix<const_value>::RowIterator row_iterator() const noexcept {
        return const_row_iterator();
    }

    /**
     * @brief Gets a const column iterator for this matrix (const version)
     * @return Column iterator with const element access
     */
    constexpr Matrix<const_value>::ColumnIterator col_iterator() const noexcept {
        return const_col_iterator();
    }

    /**
     * @brief Creates a span representing a row of the matrix
     *
     * Returns a view of the specified row. The span does not own the data,
     * so it remains valid only as long as the matrix is not modified or destroyed.
     *
     * @param Index Row index
     * @return Span view of the row, or empty span if index is out of range
     */
    constexpr mz::Span<value_type> row_span(std::integral auto Index) noexcept {
        const auto idx = static_cast<long long>(Index);
        if (idx >= 0 && idx < nrowLL()) {
            return mz::Span<value_type>(m_data + (idx * m_rLen), m_nCol);
        }
        return mz::Span<value_type>(nullptr, 0);
    }

    /**
     * @brief Creates a slice representing a column of the matrix
     *
     * Returns a view of the specified column. The slice does not own the data,
     * so it remains valid only as long as the matrix is not modified or destroyed.
     *
     * @param Index Column index
     * @return Slice view of the column, or empty slice if index is out of range
     */
    constexpr mz::Slice<value_type> col_slice(std::integral auto Index) noexcept {
        const auto idx = static_cast<long long>(Index);
        if (idx >= 0 && idx < ncolLL()) {
            return mz::Slice<value_type>(m_data + idx, m_nRow, m_rLen);
        }
        return mz::Slice<value_type>(nullptr, 0, m_rLen);
    }

    /**
     * @brief Creates a const span representing a row of the matrix
     * @param Index Row index
     * @return Const span view of the row
     */
    constexpr mz::Span<const_value> row_span(std::integral auto Index) const noexcept {
        const auto idx = static_cast<long long>(Index);
        if (idx >= 0 && idx < nrowLL()) {
            return mz::Span<const_value>(m_data + (idx * m_rLen), m_nCol);
        }
        return mz::Span<const_value>(nullptr, 0);
    }

    /**
     * @brief Creates a const slice representing a column of the matrix
     * @param Index Column index
     * @return Const slice view of the column
     */
    constexpr mz::Slice<const_value> col_slice(std::integral auto Index) const noexcept {
        const auto idx = static_cast<long long>(Index);
        if (idx >= 0 && idx < ncolLL()) {
            return mz::Slice<const_value>(m_data + idx, m_nRow, m_rLen);
        }
        return mz::Slice<const_value>(nullptr, 0, m_rLen);
    }

#endif // ZMAT_ITERATOR_FILE
#endif // ZMAT_HEADER_FILE
