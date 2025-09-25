/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_CONSTRUCTION_FILE
#define ZMAT_CONSTRUCTION_FILE

private:
    /**
     * @brief Internal constructor for creating view matrices
     *
     * @param NumRows Number of rows in the matrix
     * @param NumCols Number of columns in the matrix
     * @param LenRows Row stride (may differ from NumCols for views)
     * @param Capacity Total allocated capacity
     * @param DataPtr Pointer to the data
     * @param SharedPointer Shared pointer that owns the data
     */
    Matrix(size_type NumRows, size_type NumCols, size_type LenRows, size_type Capacity, pointer DataPtr, std::shared_ptr<T> SharedPointer) noexcept :
        MatrixBase<T>{
            static_cast<size_type>(NumRows),
            static_cast<size_type>(NumCols),
            static_cast<size_type>(LenRows),
            static_cast<size_type>(Capacity),
            DataPtr,
            std::move(SharedPointer)
    } {
    }

    /**
     * @brief Helper to copy data from another matrix
     *
     * @tparam U Source data type
     * @param src Source matrix
     */
    template <typename U>
    void copy_data_from(const Matrix<U>& src) noexcept {
        if (m_rLen == m_nCol && src.m_rLen == src.m_nCol) {
            // Fast path for contiguous data
            size_type cnt{ m_nRow * m_nCol };
            if constexpr (std::is_trivially_copyable_v<T> && std::is_same_v<T, U>) {
                memcpy(m_data, src.m_data, sizeof(T) * cnt);
            }
            else {
                for (size_type i = 0; i < cnt; i++) {
                    m_data[i] = static_cast<T>(src.m_data[i]);
                }
            }
        }
        else {
            // Handle non-contiguous data (views)
            pointer dst = m_data;
            for (size_type r = 0; r < m_nRow; r++) {
                auto src_row = src[r];
                if constexpr (std::is_trivially_copyable_v<T> && std::is_same_v<T, U>) {
                    memcpy(dst, src_row, sizeof(T) * m_nCol);
                }
                else {
                    for (size_type c = 0; c < m_nCol; c++) {
                        dst[c] = static_cast<T>(src_row[c]);
                    }
                }
                dst += m_rLen;
            }
        }
    }



public:
    /**
     * @brief Default constructor - creates an empty matrix
     */
    explicit constexpr Matrix() noexcept : MatrixBase<T>{} {
    }

    /**
     * @brief Construct a matrix with specific dimensions and capacity
     *
     * @param NumRows Number of rows
     * @param NumCols Number of columns
     * @param Capacity Optional storage capacity (defaults to NumRows*NumCols)
     */
    explicit Matrix(std::integral auto NumRows, std::integral auto NumCols, std::integral auto Capacity) noexcept :
        MatrixBase<T>{} // Initialize base class
    {
        m_nRow = static_cast<size_type>(NumRows);
        m_rLen = static_cast<size_type>(NumCols);
        m_nCol = static_cast<size_type>(NumCols);

        long long MinCAP{ mz::multiply_as_ll(NumRows, NumCols) };
        long long CAP{ static_cast<long long>(Capacity) };
        CAP = (CAP < 0) ? MinCAP : std::max(CAP, MinCAP);
        m_cap = static_cast<size_type>(CAP);
        s_Ptr = std::shared_ptr<T>(new T[CAP], std::default_delete<T[]>());
        m_data = s_Ptr.get();
    }

    /**
     * @brief Construct a matrix with specific dimensions
     *
     * @param NumRows Number of rows
     * @param NumCols Number of columns
     */
    explicit Matrix(std::integral auto NumRows, std::integral auto NumCols) noexcept : Matrix{ NumRows, NumCols, -1 } {}


    /**
     * @brief Copy constructor with type conversion
     *
     * @tparam U Source element type
     * @param rhs Source matrix
     */
    template <typename U>
        requires requires (T t, U u) { t = u; }
    Matrix(Matrix<U> const& rhs) noexcept :
        Matrix(rhs.nrows(), rhs.ncols())
    {
        copy_data_from(rhs);
    }

    /**
     * @brief Copy constructor
     *
     * @param rhs Source matrix
     */
    Matrix(Matrix const& rhs) noexcept : Matrix{ rhs.m_nRow, rhs.m_nCol }
    {
        copy_data_from(rhs);
    }

    /**
     * @brief Move constructor
     *
     * @param rhs Source matrix (will be emptied)
     */
    Matrix(Matrix&& rhs) noexcept : MatrixBase<T>(std::move(rhs)) {
    }

#endif  // ZMAT_CONSTRUCTION_FILE
#endif  // ZMAT_HEADER_FILE
