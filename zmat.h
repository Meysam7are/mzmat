/**
 * @file zmat.h
 * @brief Matrix implementation for scientific computing
 *
 * This file defines the Matrix<T> template class, a versatile matrix implementation
 * designed for numerical computing applications. The class provides extensive
 * functionality including memory management, matrix operations, views,
 * statistical functions, and I/O operations.
 *
 * The implementation is split across multiple header files that are included
 * within the class definition for better organization:
 * - mat_constructor_methods.h: Constructors and initialization methods
 * - mat_iterator.h: Row and column iterators
 * - mat_constexpr_methods.h: Compile-time constant methods
 * - mat_memory_methods.h: Memory allocation and management
 * - mat_assignment_methods.h: Assignment operators and data copying
 * - mat_view_methods.h: Matrix views and slicing operations
 * - mat_linalg_methods.h: Linear algebra operations
 * - mat_stats_methods.h: Statistical functions
 * - mat_io_methods.h: Input/output operations
 *
 * The namespace 'mz' also contains utility functions for matrix operations
 * that are defined in separate files:
 * - zmat_static.h: Matrix generation utilities
 * - zmat_stats.h: Advanced statistical functions
 * - zmat_linops.h: Linear operations and operators
 * - zmat_methods.h: Additional utility methods
 *
 * @author Meysam Zare
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifndef ZMAT_HEADER_FILE
#define ZMAT_HEADER_FILE
#pragma once
#include <iomanip>
#include <cstdint>
#include <concepts>
#include "Vector.h"

#include "RandomAccessIteratorInterface.h"

#define ZMAT_HEADER_FILE

namespace mz {

    /**
     * @brief Base class for matrix-like objects
     *
     * Contains common matrix data members and type definitions used by
     * Matrix and its related iterator classes.
     *
     * @tparam T Element type
     */
    template <typename T>
    class MatrixBase {
    public:
        /** @brief Type of the matrix elements */
        using value_type = T;
        /** @brief Pointer to matrix elements */
        using pointer = value_type*;
        /** @brief Reference to matrix elements */
        using reference = value_type&;
        /** @brief Const version of value_type */
        using const_value = value_type const;
        /** @brief Const pointer to matrix elements */
        using const_pointer = value_type const*;
        /** @brief Const reference to matrix elements */
        using const_reference = value_type const&;
        /** @brief Integer type used for indexing */
        using size_type = int;

    protected:
        /** @brief Number of rows */
        size_type m_nRow = 0;
        /** @brief Number of columns */
        size_type m_nCol = 0;
        /** @brief Length of a row (may differ from m_nCol for views) */
        size_type m_rLen = 0;
        /** @brief Capacity of the allocated memory */
        size_type m_cap = 0;
        /** @brief Pointer to the matrix data */
        pointer m_data = nullptr;
        /** @brief Shared pointer managing the matrix memory */
        std::shared_ptr<T> s_Ptr;

        // Default constructor
        MatrixBase() noexcept = default;

        // Constructor with dimensions and data
        MatrixBase(size_type rows, size_type cols, size_type rowLen, size_type capacity,
            pointer data, std::shared_ptr<T> ptr) noexcept
            : m_nRow(rows), m_nCol(cols), m_rLen(rowLen), m_cap(capacity),
            m_data(data), s_Ptr(std::move(ptr)) {
        }

        // Copy constructor
        MatrixBase(const MatrixBase& other) noexcept
            : m_nRow(other.m_nRow), m_nCol(other.m_nCol), m_rLen(other.m_rLen),
            m_cap(other.m_cap), m_data(other.m_data), s_Ptr(other.s_Ptr) {
        }

        // Move constructor
        MatrixBase(MatrixBase&& other) noexcept
            : m_nRow(other.m_nRow), m_nCol(other.m_nCol), m_rLen(other.m_rLen),
            m_cap(other.m_cap), m_data(other.m_data), s_Ptr(std::move(other.s_Ptr)) {
            other.m_nRow = 0;
            other.m_nCol = 0;
            other.m_rLen = 0;
            other.m_cap = 0;
            other.m_data = nullptr;
        }

        // Protected helper functions for basic matrix operations

        /**
         * @brief Swaps the contents of two MatrixBase objects
         */
        constexpr void swap_data(MatrixBase& other) noexcept {
            std::swap(m_nRow, other.m_nRow);
            std::swap(m_nCol, other.m_nCol);
            std::swap(m_rLen, other.m_rLen);
            std::swap(m_cap, other.m_cap);
            std::swap(m_data, other.m_data);
            s_Ptr.swap(other.s_Ptr);
        }

    };

    /**
     * @brief Matrix template class
     *
     * A general-purpose matrix class supporting various operations including
     * construction, memory management, views, linear algebra operations,
     * statistical functions, and I/O operations.
     *
     * The implementation is designed to handle shared memory efficiently,
     * allowing matrix views and slices without data duplication.
     *
     * @tparam T Element type
     */
    template <typename T>
    class Matrix : public MatrixBase<T> {
    public:
        // Import types from base class to avoid using this->
        using Base = typename MatrixBase<T>;
        using typename MatrixBase<T>::value_type;
        using typename MatrixBase<T>::pointer;
        using typename MatrixBase<T>::reference;
        using typename MatrixBase<T>::const_value;
        using typename MatrixBase<T>::const_pointer;
        using typename MatrixBase<T>::const_reference;
        using typename MatrixBase<T>::size_type;
    private:
        // Import protected members from base class
        using MatrixBase<T>::m_nRow;
        using MatrixBase<T>::m_nCol;
        using MatrixBase<T>::m_rLen;
        using MatrixBase<T>::m_cap;
        using MatrixBase<T>::m_data;
        using MatrixBase<T>::s_Ptr;
        using MatrixBase<T>::swap_data;

        /**
         * @brief Swaps two matrices
         * @param l Left matrix
         * @param r Right matrix
         */
        friend void swap(Matrix& l, Matrix& r) noexcept { l.swap_data(r); }

        /**
         * @brief Swaps a matrix with a temporary (rvalue) matrix
         * @param l Left matrix
         * @param r Right matrix (rvalue)
         */
        friend void swap(Matrix& l, Matrix&& r) noexcept { swap(l, r); }

        /** @brief Friend declaration to allow matrix type conversions */
        template<class U> friend class Matrix;

        /**
         * @brief Stream output operator
         * @param os Output stream
         * @param m Matrix to display
         * @return Reference to the output stream
         */
        friend std::ostream& operator << (std::ostream& os, mz::Matrix<T> const& m) { return m.display(os); }

    public:
        /**
         * @brief Gets the number of shared references to this matrix's memory
         * @return Reference count
         */
        size_type nshares() const noexcept { return s_Ptr.use_count(); }

        /**
         * @brief Checks if this matrix shares its memory with other matrices
         * @return true if memory is shared, false otherwise
         */
        bool shared() const noexcept { return s_Ptr.use_count() > 1; }

        /**
         * @brief Gets the shared_ptr managing this matrix's memory
         * @return Shared pointer to the matrix data
         */
        constexpr std::shared_ptr<T> get_shared() noexcept { return s_Ptr; }

        /**
         * @brief Gets a const shared_ptr to this matrix's memory
         * @return Const shared pointer to the matrix data
         */
        constexpr std::shared_ptr<T const> get_shared() const noexcept { return s_Ptr; }

        /**
         * @brief Row access operator (zero-based indexing)
         *
         * Returns a pointer to the beginning of the specified row.
         *
         * @param i Row index
         * @return Pointer to the beginning of the row
         */
        constexpr pointer operator [](std::integral auto i) noexcept {
            return m_data + i * m_rLen;
        }

        /**
         * @brief Const row access operator (zero-based indexing)
         *
         * Returns a const pointer to the beginning of the specified row.
         *
         * @param i Row index
         * @return Const pointer to the beginning of the row
         */
        constexpr const_pointer operator [](std::integral auto i) const noexcept {
            return m_data + i * m_rLen;
        }

        /**
         * @brief Element access operator (zero-based indexing)
         *
         * Returns a reference to the element at the specified position.
         *
         * @param r Row index
         * @param c Column index
         * @return Reference to the element
         */
        constexpr T& operator ()(std::integral auto r, std::integral auto c) noexcept {
            return m_data[r * m_rLen + c];
        }

        /**
         * @brief Const element access operator (zero-based indexing)
         *
         * Returns a const reference to the element at the specified position.
         *
         * @param r Row index
         * @param c Column index
         * @return Const reference to the element
         */
        constexpr T const& operator ()(std::integral auto r, std::integral auto c) const noexcept {
            return this->m_data[r * m_rLen + c];
        }

        /**
         * @brief Bounds-checked row access
         *
         * Returns a pointer to the beginning of the specified row with bounds checking.
         *
         * @param Index Row index
         * @return Pointer to the beginning of the row
         * @throws std::invalid_argument If the index is out of bounds
         */
        pointer ptr(std::integral auto Index) {
            long long IDX{ static_cast<long long>(Index) };
            if (IDX < this->nrowLL()) return operator[](Index);
            throw std::invalid_argument("Matrix::ptr: index out of range");
        }

        /**
         * @brief Bounds-checked const row access
         *
         * Returns a const pointer to the beginning of the specified row with bounds checking.
         *
         * @param Index Row index
         * @return Const pointer to the beginning of the row
         * @throws std::invalid_argument If the index is out of bounds
         */
        const_pointer ptr(index_type Index) const {
            return const_cast<Matrix*>(this)->ptr(Index);
        }

        //---------------------------------------------------------------------
        // The following sections include methods from separate header files
        //---------------------------------------------------------------------

        // Constructor and initialization methods
#include "mat_constructor_methods.h"

// Row and column iterators
#include "mat_iterator.h"

// Compile-time constant methods
#include "mat_constexpr_methods.h"

// Memory allocation and management
#include "mat_memory_methods.h"

// Assignment operators and data copying
#include "mat_assignment_methods.h"

// Matrix views and slicing operations
#include "mat_view_methods.h"

// Linear algebra operations
#include "mat_linalg_methods.h"

// Statistical functions
#include "mat_stats_methods.h"

// Input/output operations
#include "mat_io_methods.h"

    };

} // namespace mz

/**
 * @brief Integer matrix type alias
 *
 * A convenience alias for matrices with integer elements.
 */
using IMAT = mz::Matrix<int>;

/**
 * @brief Boolean matrix type alias
 *
 * A convenience alias for matrices with boolean elements.
 */
using BMAT = mz::Matrix<bool>;

/**
 * @brief Character matrix type alias
 *
 * A convenience alias for matrices with character elements.
 */
using CMAT = mz::Matrix<char>;

/**
 * @brief Double-precision matrix type alias
 *
 * A convenience alias for matrices with double-precision floating-point elements.
 */
using DMAT = mz::Matrix<double>;

// Include additional matrix utility implementations
#include "zmat_static.h"
#include "zmat_stats.h"
#include "zmat_linops.h"
#include "zmat_methods.h"

#endif // ZMAT_HEADER_FILE
