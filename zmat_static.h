#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_STATIC_FILE
#define ZMAT_STATIC_FILE
#pragma once

#include <limits>
#include <random>
#include <stdexcept>
#include <format>

namespace mz {
    namespace mat {
        //---------------------------------------------------------------------
        // Matrix Validation
        //---------------------------------------------------------------------

        /**
         * @brief Validates that all matrix elements are finite
         *
         * Checks every element in the matrix to ensure it contains a valid finite value.
         * Used for validating numerical operations.
         *
         * @tparam T Floating-point type
         * @param M Matrix to validate
         * @throws std::invalid_argument If any element is not finite
         */
        template <mz::Floating T>
        void validate(const mz::Matrix<T>& M) {
            for (size_type r = 0; r < M.nrows(); r++) {
                auto row = M[r];
                for (size_type c = 0; c < M.ncols(); c++) {
                    if (!_finite(row[c])) {
                        throw std::invalid_argument(
                            std::format("validate mz::Matrix<floating>[{},{}]: M[{},{}] not finite.",
                                M.nrows(), M.ncols(), r, c));
                    }
                }
            }
        }

        //---------------------------------------------------------------------
        // Special Matrix Generation
        //---------------------------------------------------------------------

        /**
         * @brief Creates an identity matrix of the specified dimension
         *
         * @tparam T Element type
         * @param dimension Size of the matrix (rows and columns)
         * @return Identity matrix of size dimension × dimension
         */
        template <typename T>
        mz::Matrix<T> EuclideanBase(long long dimension) {
            if (dimension < 0) {
                throw std::invalid_argument("EuclideanBase: dimension cannot be negative");
            }

            mz::Matrix<T> result(dimension, dimension);
            result = T(0);  // Initialize all elements to zero

            // Set diagonal elements to one
            for (auto i = 0; i < dimension; i++) {
                result[i][i] = T(1);
            }

            return result;
        }

        /**
         * @brief Creates a matrix with two identity matrices stacked vertically
         *
         * @tparam T Element type
         * @param dimension Size of each identity matrix
         * @return Matrix of size (2*dimension) × dimension
         */
        template <typename T>
        mz::Matrix<T> EuclideanBiBase(long long dimension) {
            mz::Matrix<T> base = EuclideanBase<T>(dimension);
            return r_(base, base);  // Stack the identity matrix twice vertically
        }

        /**
         * @brief Creates a matrix containing positive and negative unit vectors
         *
         * Generates a matrix where the first 'dimension' rows are the standard basis
         * vectors and the next 'dimension' rows are their negations.
         *
         * @tparam T Element type
         * @param dimension Number of dimensions
         * @return Matrix of size (2*dimension) × dimension
         */
        template <typename T>
        mz::Matrix<T> EuclideanRays(long long dimension) {
            if (dimension < 0) {
                throw std::invalid_argument("EuclideanRays: dimension cannot be negative");
            }

            auto numRows = dimension * 2;
            mz::Matrix<T> result(numRows, dimension);
            result = T(0);  // Initialize all elements to zero

            // Set the positive and negative unit vectors
            for (auto i = 0; i < dimension; i++) {
                result[i][i] = T(1);                 // Positive unit vector
                result[i + dimension][i] = T(-1);    // Negative unit vector
            }

            return result;
        }

        //---------------------------------------------------------------------
        // Random Number Generation
        //---------------------------------------------------------------------

        /**
         * @brief Generates a random floating point number using a specific seed
         *
         * @param seed Random number generator seed
         * @param bound Maximum absolute value of the result
         * @return Random value in range [-bound, bound]
         */
        inline double random(unsigned seed = 0, double bound = 1e3) {
            std::default_random_engine generator(seed);
            std::uniform_real_distribution<double> distribution(-bound, +bound);
            return distribution(generator);
        }

        /**
         * @brief Generates a random floating point number using a time-based seed
         *
         * @param bound Maximum absolute value of the result
         * @return Random value in range [-bound, bound]
         */
        inline double random(double bound = 1e3) {
            unsigned seed = nanoseed();  // Assumed to be defined elsewhere
            std::default_random_engine generator(seed);
            std::uniform_real_distribution<double> distribution(-bound, +bound);
            return distribution(generator);
        }

        /**
         * @brief Fills a matrix with random values
         *
         * @tparam T Element type
         * @param M Matrix to fill with random values
         * @param seed Random number generator seed
         */
        template <class T>
        inline void random(mz::Matrix<T>& M, unsigned seed) {
            using pointer = typename mz::Matrix<T>::pointer;

            std::default_random_engine generator(seed);
            std::uniform_real_distribution<double> distribution(-1e3, +1e3);

            for (size_type r = 0; r < M.nrows(); r++) {
                pointer row = M[r];
                for (size_type c = 0; c < M.ncols(); c++) {
                    row[c] = static_cast<T>(distribution(generator));
                }
            }
        }

        /**
         * @brief Overload for temporary matrix references
         *
         * Allows direct use with rvalue references like random(std::move(M), seed)
         *
         * @tparam T Element type
         * @param M Matrix to fill with random values
         * @param seed Random number generator seed
         */
        template <class T>
        inline void random(mz::Matrix<T>&& M, unsigned seed) {
            random(M, seed);
        }

        /**
         * @brief Creates a new matrix filled with random values
         *
         * @tparam T Element type
         * @param numRows Number of rows
         * @param numCols Number of columns
         * @param seed Random number generator seed
         * @return New matrix of size numRows × numCols filled with random values
         */
        template <class T>
        inline mz::Matrix<T> random(unsigned numRows, unsigned numCols, unsigned seed) {
            mz::Matrix<T> result(numRows, numCols);
            random(result, seed);
            return result;
        }

        //---------------------------------------------------------------------
        // Matrix Concatenation
        //---------------------------------------------------------------------

        /**
         * @brief Appends matrices vertically (row-wise)
         *
         * @tparam T Result type
         * @tparam U First matrix element type
         * @tparam P Second matrix element type
         * @param C [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different column counts
         */
        template <typename T, typename U, typename P>
        inline void append_rows(mz::Matrix<T>& C, const mz::Matrix<U>& A, const mz::Matrix<P>& B) {
            size_type numRowsA = A.nrows();
            size_type numColsA = A.ncols();
            size_type numRowsB = B.nrows();

            if (numColsA != B.ncols()) {
                throw std::invalid_argument(
                    std::format("append_rows: column dimension mismatch: {} != {}",
                        numColsA, B.ncols()));
            }

            // Resize destination matrix
            C.resize(numRowsA + numRowsB, numColsA);

            // Copy rows from matrix A
            for (size_type r = 0; r < numRowsA; r++) {
                auto destRow = C[r];
                auto srcRow = A[r];
                for (size_type c = 0; c < numColsA; c++) {
                    destRow[c] = static_cast<T>(srcRow[c]);
                }
            }

            // Copy rows from matrix B
            for (size_type r = 0; r < numRowsB; r++) {
                auto destRow = C[numRowsA + r];
                auto srcRow = B[r];
                for (size_type c = 0; c < numColsA; c++) {
                    destRow[c] = static_cast<T>(srcRow[c]);
                }
            }
        }

        /**
         * @brief Appends matrices horizontally (column-wise)
         *
         * @tparam T Result type
         * @tparam U First matrix element type
         * @tparam P Second matrix element type
         * @param C [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different row counts
         */
        template <typename T, typename U, typename P>
        inline void append_columns(mz::Matrix<T>& C, const mz::Matrix<U>& A, const mz::Matrix<P>& B) {
            size_type numRowsA = A.nrows();
            size_type numColsA = A.ncols();
            size_type numColsB = B.ncols();

            if (numRowsA != B.nrows()) {
                throw std::invalid_argument(
                    std::format("append_columns: row dimension mismatch: {} != {}",
                        numRowsA, B.nrows()));
            }

            // Resize destination matrix
            C.resize(numRowsA, numColsA + numColsB);

            // Copy each row as a combination of the corresponding rows from A and B
            for (size_type r = 0; r < numRowsA; r++) {
                auto rowA = A[r];
                auto rowB = B[r];
                auto rowC = C[r];

                // Copy elements from A
                for (size_type c = 0; c < numColsA; c++) {
                    rowC[c] = static_cast<T>(rowA[c]);
                }

                // Copy elements from B
                for (size_type c = 0; c < numColsB; c++) {
                    rowC[numColsA + c] = static_cast<T>(rowB[c]);
                }
            }
        }

        /**
         * @brief Concatenates matrices vertically (shorthand for append_rows)
         *
         * @tparam T Element type
         * @param a First matrix
         * @param b Second matrix
         * @return New matrix with a on top of b
         */
        template<class T>
        inline mz::Matrix<T> r_(const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            mz::Matrix<T> result;
            append_rows(result, a, b);
            return result;
        }

        /**
         * @brief Concatenates matrices horizontally (shorthand for append_columns)
         *
         * @tparam T Element type
         * @param a First matrix
         * @param b Second matrix
         * @return New matrix with a to the left of b
         */
        template<class T>
        inline mz::Matrix<T> c_(const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            mz::Matrix<T> result;
            append_columns(result, a, b);
            return result;
        }

        /**
         * @brief Version of r_ that uses a preallocated result matrix
         *
         * @tparam T Element type
         * @param c Result matrix (must have correct dimensions)
         * @param a First source matrix
         * @param b Second source matrix
         * @throws std::invalid_argument If result matrix has incorrect dimensions
         */
        template<class T>
        inline void r_(mz::Matrix<T>&& c, const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            if (c.nrows() == a.nrows() + b.nrows() &&
                c.ncols() == a.ncols() &&
                c.ncols() == b.ncols()) {
                append_rows(c, a, b);
            }
            else {
                throw std::invalid_argument(
                    std::format("r_: dimension mismatch: result({},{}) != combined({},{})",
                        c.nrows(), c.ncols(), a.nrows() + b.nrows(), a.ncols()));
            }
        }

        /**
         * @brief Version of c_ that uses a preallocated result matrix
         *
         * @tparam T Element type
         * @param c Result matrix (must have correct dimensions)
         * @param a First source matrix
         * @param b Second source matrix
         * @throws std::invalid_argument If result matrix has incorrect dimensions
         */
        template<class T>
        inline void c_(mz::Matrix<T>&& c, const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            if (c.ncols() == a.ncols() + b.ncols() &&
                c.nrows() == a.nrows() &&
                c.nrows() == b.nrows()) {
                append_columns(c, a, b);
            }
            else {
                throw std::invalid_argument(
                    std::format("c_: dimension mismatch: result({},{}) != combined({},{})",
                        c.nrows(), c.ncols(), a.nrows(), a.ncols() + b.ncols()));
            }
        }

        //---------------------------------------------------------------------
        // Kronecker Product Operations
        //---------------------------------------------------------------------

        /**
         * @brief Computes the Kronecker sum of two matrices
         *
         * For each element pair (i,j) from matrix a and (k,l) from matrix b,
         * computes a[i][j] + b[k][l] and places it in the result matrix.
         *
         * @tparam T Result type
         * @tparam U First matrix type
         * @tparam W Second matrix type
         * @param res [out] Destination matrix
         * @param a First source matrix
         * @param b Second source matrix
         * @throws std::invalid_argument If matrices have different column counts
         */
        template <typename T, typename U, typename W>
        inline void kron_sum(mz::Matrix<T>& res, const mz::Matrix<U>& a, const mz::Matrix<W>& b) {
            size_type numColsA = a.ncols();

            if (numColsA != b.ncols()) {
                throw std::invalid_argument(
                    std::format("kron_sum: incompatible dimensions: {} != {}",
                        numColsA, b.ncols()));
            }

            size_type numRowsA = a.nrows();
            size_type numRowsB = b.nrows();
            size_type totalRows = numRowsA * numRowsB;

            // Resize result matrix
            res.resize(totalRows, numColsA);

            // Compute Kronecker sum
            size_type resultRow = 0;
            for (size_type ra = 0; ra < numRowsA; ra++) {
                auto rowA = a[ra];
                for (size_type rb = 0; rb < numRowsB; rb++) {
                    auto rowB = b[rb];
                    auto resultRowPtr = res[resultRow++];

                    for (size_type c = 0; c < numColsA; c++) {
                        resultRowPtr[c] = static_cast<T>(rowA[c] + rowB[c]);
                    }
                }
            }
        }

        /**
         * @brief Computes the Kronecker bit-wise AND of two matrices
         *
         * For each element pair (i,j) from matrix a and (k,l) from matrix b,
         * computes a[i][j] & b[k][l] and places it in the result matrix.
         *
         * @tparam T Element type (must support bitwise AND)
         * @param res [out] Destination matrix
         * @param a First source matrix
         * @param b Second source matrix
         * @throws std::invalid_argument If matrices have different column counts
         */
        template <typename T = unsigned char>
            requires requires (T x, T y, T z) { x = y & z; }
        inline void kron_and(mz::Matrix<T>& res, const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            using const_pointer = typename mz::Matrix<T>::const_pointer;
            using pointer = typename mz::Matrix<T>::pointer;

            size_type numColsA = a.ncols();

            if (b.ncols() != numColsA) {
                throw std::invalid_argument(
                    std::format("kron_and: column dimension mismatch: {} != {}",
                        numColsA, b.ncols()));
            }

            size_type numRowsA = a.nrows();
            size_type numRowsB = b.nrows();
            res.resize(numRowsA * numRowsB, numColsA);

            // Compute Kronecker AND
            size_type resultRow = 0;
            for (size_type ra = 0; ra < numRowsA; ra++) {
                const_pointer arow = a[ra];
                for (size_type rb = 0; rb < numRowsB; rb++) {
                    const_pointer brow = b[rb];
                    pointer crow = res[resultRow++];

                    for (size_type c = 0; c < numColsA; c++) {
                        crow[c] = arow[c] & brow[c];
                    }
                }
            }
        }

        /**
         * @brief Overload for temporary matrix references (kron_sum)
         */
        template <typename T, typename U, typename W>
        inline void kron_sum(mz::Matrix<T>&& res, const mz::Matrix<U>& a, const mz::Matrix<W>& b) {
            kron_sum(res, a, b);
        }

        /**
         * @brief Overload for temporary matrix references (kron_and)
         */
        template <typename T = unsigned char>
            requires requires (T x, T y, T z) { x = y & z; }
        inline void kron_and(mz::Matrix<T>&& res, const mz::Matrix<T>& a, const mz::Matrix<T>& b) {
            kron_and(res, a, b);
        }

        /**
         * @brief Computes the Minkowski sum of two point sets (matrices)
         *
         * For each point in A and each point in B, computes the sum and
         * adds it to the result matrix.
         *
         * @tparam T Result type
         * @tparam U First matrix type
         * @tparam W Second matrix type
         * @param M [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different column counts
         */
        template <typename T, typename U, typename W>
        void MinkowskiSum(mz::Matrix<T>& M, const mz::Matrix<U>& A, const mz::Matrix<W>& B)
        {
            if (A.ncols() != B.ncols()) {
                throw std::invalid_argument(
                    std::format("MinkowskiSum: dimension mismatch: {} != {}",
                        A.shape(), B.shape()));
            }

            size_type numCols = A.ncols();
            size_type numRowsA = A.nrows();
            size_type numRowsB = B.nrows();
            size_type totalRows = numRowsA * numRowsB;

            M.resize(totalRows, numCols);

            // Compute Minkowski sum
            size_type resultRow = 0;
            for (size_type ra = 0; ra < numRowsA; ra++) {
                auto rowA = A[ra];
                for (size_type rb = 0; rb < numRowsB; rb++) {
                    auto rowB = B[rb];
                    auto resultRowPtr = M[resultRow++];

                    for (size_type c = 0; c < numCols; c++) {
                        resultRowPtr[c] = static_cast<T>(rowA[c] + rowB[c]);
                    }
                }
            }
        }

        //---------------------------------------------------------------------
        // Element-wise Operations
        //---------------------------------------------------------------------

        /**
         * @brief Element-wise addition of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param res [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different dimensions
         */
        template <typename R, typename T, typename U>
        void elem_add(mz::Matrix<R>& res, const mz::Matrix<T>& A, const mz::Matrix<U>& B)
        {
            size_type numRows = A.nrows();
            size_type numCols = A.ncols();

            if (numRows < 0 || numCols < 0 || numRows != B.nrows() || numCols != B.ncols()) {
                throw std::invalid_argument(
                    std::format("elem_add: dimension mismatch: ({},{}) != ({},{})",
                        numRows, numCols, B.nrows(), B.ncols()));
            }

            // Resize result matrix if needed
            if (numRows != res.nrows() || numCols != res.ncols()) {
                res.resize(numRows, numCols);
            }

            // Perform element-wise addition
            for (size_type r = 0; r < numRows; r++) {
                auto resRow = res[r];
                auto aRow = A[r];
                auto bRow = B[r];

                for (size_type c = 0; c < numCols; c++) {
                    resRow[c] = static_cast<R>(aRow[c] + bRow[c]);
                }
            }
        }

        /**
         * @brief Element-wise subtraction of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param res [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different dimensions or
         *                               if result matrix is shared and has wrong size
         */
        template <typename R, typename T, typename U>
        void elem_sub(mz::Matrix<R>& res, const mz::Matrix<T>& A, const mz::Matrix<U>& B)
        {
            size_type numRows = A.nrows();
            size_type numCols = A.ncols();

            if (numRows < 0 || numCols < 0 || numRows != B.nrows() || numCols != B.ncols()) {
                throw std::invalid_argument(
                    std::format("elem_sub: dimension mismatch: ({},{}) != ({},{})",
                        numRows, numCols, B.nrows(), B.ncols()));
            }

            // Resize result matrix if needed
            if (numRows != res.nrows() || numCols != res.ncols()) {
                if (res.shared()) {
                    throw std::invalid_argument(
                        "elem_sub: shared destination matrix cannot be resized");
                }
                res.resize(numRows, numCols);
            }

            // Perform element-wise subtraction
            for (size_type r = 0; r < numRows; r++) {
                auto resRow = res[r];
                auto aRow = A[r];
                auto bRow = B[r];

                for (size_type c = 0; c < numCols; c++) {
                    resRow[c] = static_cast<R>(aRow[c] - bRow[c]);
                }
            }
        }

        /**
         * @brief Element-wise multiplication of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param res [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different dimensions or
         *                               if result matrix is shared and has wrong size
         */
        template <typename R, typename T, typename U>
        void elem_mul(mz::Matrix<R>& res, const mz::Matrix<T>& A, const mz::Matrix<U>& B)
        {
            size_type numRows = A.nrows();
            size_type numCols = A.ncols();

            if (numRows < 0 || numCols < 0 || numRows != B.nrows() || numCols != B.ncols()) {
                throw std::invalid_argument(
                    std::format("elem_mul: dimension mismatch: ({},{}) != ({},{})",
                        numRows, numCols, B.nrows(), B.ncols()));
            }

            // Resize result matrix if needed
            if (numRows != res.nrows() || numCols != res.ncols()) {
                if (res.shared()) {
                    throw std::invalid_argument(
                        "elem_mul: shared destination matrix cannot be resized");
                }
                res.resize(numRows, numCols);
            }

            // Perform element-wise multiplication
            for (size_type r = 0; r < numRows; r++) {
                auto resRow = res[r];
                auto aRow = A[r];
                auto bRow = B[r];

                for (size_type c = 0; c < numCols; c++) {
                    resRow[c] = static_cast<R>(aRow[c] * bRow[c]);
                }
            }
        }

        /**
         * @brief Element-wise division of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param res [out] Destination matrix
         * @param A First source matrix
         * @param B Second source matrix
         * @throws std::invalid_argument If matrices have different dimensions,
         *                               if result matrix is shared and has wrong size,
         *                               or if division by zero occurs
         */
        template <typename R, typename T, typename U>
        void elem_div(mz::Matrix<R>& res, const mz::Matrix<T>& A, const mz::Matrix<U>& B)
        {
            size_type numRows = A.nrows();
            size_type numCols = A.ncols();

            if (numRows < 0 || numCols < 0 || numRows != B.nrows() || numCols != B.ncols()) {
                throw std::invalid_argument(
                    std::format("elem_div: dimension mismatch: ({},{}) != ({},{})",
                        numRows, numCols, B.nrows(), B.ncols()));
            }

            // Resize result matrix if needed
            if (numRows != res.nrows() || numCols != res.ncols()) {
                if (res.shared()) {
                    throw std::invalid_argument(
                        "elem_div: shared destination matrix cannot be resized");
                }
                res.resize(numRows, numCols);
            }

            const U zero = U(0);

            // Perform element-wise division with zero check
            for (size_type r = 0; r < numRows; r++) {
                auto resRow = res[r];
                auto aRow = A[r];
                auto bRow = B[r];

                for (size_type c = 0; c < numCols; c++) {
                    if (bRow[c] == zero) {
                        throw std::invalid_argument(
                            std::format("elem_div: division by zero at position [{},{}]", r, c));
                    }
                    resRow[c] = static_cast<R>(aRow[c] / bRow[c]);
                }
            }
        }

        /**
         * @brief Creates a new matrix as the element-wise sum of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param A First source matrix
         * @param B Second source matrix
         * @return New matrix containing element-wise sums
         */
        template <typename R, typename T, typename U>
        mz::Matrix<R> elem_add(const mz::Matrix<T>& A, const mz::Matrix<U>& B) {
            mz::Matrix<R> res;
            elem_add(res, A, B);
            return res;
        }

        /**
         * @brief Creates a new matrix as the element-wise difference of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param A First source matrix
         * @param B Second source matrix
         * @return New matrix containing element-wise differences
         */
        template <typename R, typename T, typename U>
        mz::Matrix<R> elem_sub(const mz::Matrix<T>& A, const mz::Matrix<U>& B) {
            mz::Matrix<R> res;
            elem_sub(res, A, B);
            return res;
        }

        /**
         * @brief Creates a new matrix as the element-wise product of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param A First source matrix
         * @param B Second source matrix
         * @return New matrix containing element-wise products
         */
        template <typename R, typename T, typename U>
        mz::Matrix<R> elem_mul(const mz::Matrix<T>& A, const mz::Matrix<U>& B) {
            mz::Matrix<R> res;
            elem_mul(res, A, B);
            return res;
        }

        /**
         * @brief Creates a new matrix as the element-wise quotient of two matrices
         *
         * @tparam R Result type
         * @tparam T First matrix type
         * @tparam U Second matrix type
         * @param A First source matrix
         * @param B Second source matrix
         * @return New matrix containing element-wise quotients
         */
        template <typename R, typename T, typename U>
        mz::Matrix<R> elem_div(const mz::Matrix<T>& A, const mz::Matrix<U>& B) {
            mz::Matrix<R> res;
            elem_div(res, A, B);
            return res;
        }

    } // namespace mat
} // namespace mz

//---------------------------------------------------------------------
// Global Operators
//---------------------------------------------------------------------

/**
 * @brief Equality comparison for matrices
 *
 * @tparam T First matrix element type
 * @tparam U Second matrix element type
 * @param lhs First matrix
 * @param rhs Second matrix
 * @return true if matrices have same dimensions and identical elements
 */
template <typename T, typename U>
inline bool operator == (const mz::Matrix<T>& lhs, const mz::Matrix<U>& rhs) {
    // Check dimensions first (fast fail)
    if (lhs.nrows() != rhs.nrows() || lhs.ncols() != rhs.ncols()) {
        return false;
    }

    // Compare elements
    for (size_type r = 0; r < lhs.nrows(); r++) {
        auto lrow = lhs[r];
        auto rrow = rhs[r];
        for (size_type c = 0; c < lhs.ncols(); c++) {
            if (lrow[c] != rrow[c]) {
                return false;
            }
        }
    }

    return true;
}

/**
 * @brief Inequality comparison for matrices
 *
 * @tparam T First matrix element type
 * @tparam U Second matrix element type
 * @param lhs First matrix
 * @param rhs Second matrix
 * @return true if matrices differ in dimensions or any elements
 */
template <typename T, typename U>
inline bool operator != (const mz::Matrix<T>& lhs, const mz::Matrix<U>& rhs) {
    return !(lhs == rhs);
}

/**
 * @brief Matrix subtraction operator
 *
 * @tparam T Matrix element type
 * @param A First matrix
 * @param B Second matrix
 * @return New matrix containing A - B
 */
template <typename T>
mz::Matrix<T> operator - (const mz::Matrix<T>& A, const mz::Matrix<T>& B) {
    mz::Matrix<T> res;
    mz::mat::elem_sub(res, A, B);
    return res;
}

/**
 * @brief Matrix addition operator
 *
 * @tparam T Matrix element type
 * @param A First matrix
 * @param B Second matrix
 * @return New matrix containing A + B
 */
template <typename T>
mz::Matrix<T> operator + (const mz::Matrix<T>& A, const mz::Matrix<T>& B) {
    mz::Matrix<T> res;
    mz::mat::elem_add(res, A, B);
    return res;
}

#endif // ZMAT_STATIC_FILE
#endif // ZMAT_HEADER_FILE
