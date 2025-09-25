#ifdef ZMAT_HEADER_FILE
#ifndef ZMAT_STATS_FILE
#define ZMAT_STATS_FILE

#pragma once
#include <random>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include "Vector.h"
#include "zmat.h"


namespace mz {
    namespace mat {

        //---------------------------------------------------------------------
        // Matrix Value Statistics
        //---------------------------------------------------------------------

        /**
         * @brief Finds the maximum value in a matrix
         *
         * @tparam T Element type (must be arithmetic)
         * @param M Input matrix
         * @return The maximum value in the matrix, or 0 if matrix is empty
         */
        template <mz::Arithmetic T>
        typename mz::Matrix<T>::value_type max(const mz::Matrix<T>& M)
        {
            using value_type = typename mz::Matrix<T>::value_type;
            using const_pointer = typename mz::Matrix<T>::const_pointer;

            size_type nR = M.nrows();
            size_type nC = M.ncols();

            if (nR == 0 || nC == 0) {
                return value_type(0);
            }

            // Start with first element
            const_pointer row = M[0];
            value_type result = *row++;

            // Process first row
            for (size_type c = 1; c < nC; ++c) {
                result = std::max(result, *row++);
            }

            // Process remaining rows
            for (size_type r = 1; r < nR; ++r) {
                row = M[r];
                for (size_type c = 0; c < nC; ++c) {
                    result = std::max(result, *row++);
                }
            }

            return result;
        }

        /**
         * @brief Finds the minimum value in a matrix
         *
         * @tparam T Element type (must be arithmetic)
         * @param M Input matrix
         * @return The minimum value in the matrix, or 0 if matrix is empty
         */
        template <mz::Arithmetic T>
        typename mz::Matrix<T>::value_type min(const mz::Matrix<T>& M)
        {
            using value_type = typename mz::Matrix<T>::value_type;
            using const_pointer = typename mz::Matrix<T>::const_pointer;

            size_type nR = M.nrows();
            size_type nC = M.ncols();

            if (nR == 0 || nC == 0) {
                return value_type(0);
            }

            // Start with first element
            const_pointer row = M[0];
            value_type result = *row++;

            // Process first row
            for (size_type c = 1; c < nC; ++c) {
                result = std::min(result, *row++);
            }

            // Process remaining rows
            for (size_type r = 1; r < nR; ++r) {
                row = M[r];
                for (size_type c = 0; c < nC; ++c) {
                    result = std::min(result, *row++);
                }
            }

            return result;
        }

        /**
         * @brief Finds both minimum and maximum values in a matrix
         *
         * @tparam T Element type
         * @param minVal [out] Receives the minimum value
         * @param maxVal [out] Receives the maximum value
         * @param M Input matrix
         */
        template <class T>
        void extremums(typename mz::Matrix<T>::reference minVal,
            typename mz::Matrix<T>::reference maxVal,
            const mz::Matrix<T>& M)
        {
            using value_type = typename mz::Matrix<T>::value_type;
            using const_pointer = typename mz::Matrix<T>::const_pointer;
            using const_reference = typename mz::Matrix<T>::const_reference;

            size_type nR = M.nrows();
            size_type nC = M.ncols();

            if (nR == 0 || nC == 0) {
                minVal = std::numeric_limits<value_type>::max();
                maxVal = std::numeric_limits<value_type>::lowest();
                return;
            }

            // Initialize with first element
            const_pointer firstRow = M[0];
            minVal = maxVal = firstRow[0];

            // Process first row starting from second element
            for (size_type c = 1; c < nC; ++c) {
                const_reference val = firstRow[c];
                minVal = std::min(minVal, val);
                maxVal = std::max(maxVal, val);
            }

            // Process remaining rows
            for (size_type r = 1; r < nR; ++r) {
                const_pointer row = M[r];
                for (size_type c = 0; c < nC; ++c) {
                    const_reference val = row[c];
                    minVal = std::min(minVal, val);
                    maxVal = std::max(maxVal, val);
                }
            }
        }

        //---------------------------------------------------------------------
        // Column-wise Statistics
        //---------------------------------------------------------------------

        /**
         * @brief Computes min/max bounds for each column of a matrix
         *
         * @tparam T Element type
         * @param minVec [out] Vector to receive minimum values for each column
         * @param maxVec [out] Vector to receive maximum values for each column
         * @param M Input matrix
         * @param initialize If true, initializes min/max with the first row values
         * @throws std::invalid_argument if output vectors have incorrect size
         */
        template <class T>
        void column_bounds(mz::Vector<T>& minVec,
            mz::Vector<T>& maxVec,
            const mz::Matrix<T>& M,
            bool initialize)
        {
            using const_pointer = typename mz::Matrix<T>::const_pointer;

            size_type nR = M.nrows();
            size_type nC = M.ncols();

            if (minVec.size() != nC || maxVec.size() != nC) {
                throw std::invalid_argument("column_bounds: output vectors must match matrix column count");
            }

            // Empty matrix case
            if (nR == 0 || nC == 0) {
                return;
            }

            size_type startRow = 0;

            // Initialize with first row if requested
            if (initialize && nR > 0) {
                const_pointer firstRow = M[0];
                for (size_type c = 0; c < nC; ++c) {
                    minVec[c] = maxVec[c] = firstRow[c];
                }
                startRow = 1;
            }

            // Process remaining rows
            for (size_type r = startRow; r < nR; ++r) {
                const_pointer row = M[r];
                for (size_type c = 0; c < nC; ++c) {
                    T val = row[c];
                    if (val < minVec[c]) {
                        minVec[c] = val;
                    }
                    else if (val > maxVec[c]) {
                        maxVec[c] = val;
                    }
                }
            }
        }

        //---------------------------------------------------------------------
        // Distance Metrics
        //---------------------------------------------------------------------

        /**
         * @brief Computes the squared Euclidean distance between two vectors
         *
         * @tparam T First vector element type
         * @tparam U Second vector element type
         * @param dim Number of dimensions (vector length)
         * @param p Pointer to first vector
         * @param q Pointer to second vector
         * @return The squared Euclidean distance
         */
        template <class T, class U>
        inline T d2(size_type dim, const T* p, const U* q) {
            T sum = T(0);
            for (size_type i = 0; i < dim; ++i) {
                T diff = p[i] - q[i];
                sum += diff * diff;
            }
            return sum;
        }

        /**
         * @brief Finds the maximum L2 (Euclidean) distance between corresponding rows
         * of two matrices
         *
         * @tparam T First matrix element type
         * @tparam U Second matrix element type
         * @param a First matrix
         * @param b Second matrix
         * @return The maximum squared Euclidean distance between corresponding rows
         */
        template <class T, class U>
        inline T L2rows(const mz::Matrix<T>& a, const mz::Matrix<U>& b) {
            using value_type = typename mz::Matrix<T>::value_type;

            size_type nR = a.nrows();
            size_type nC = a.ncols();

            if (nR != b.nrows() || nC != b.ncols()) {
                throw std::invalid_argument("L2rows: matrix dimensions must match");
            }

            if (nR == 0 || nC == 0) {
                return value_type(0);
            }

            value_type maxDist = d2(nC, a[0], b[0]);

            for (size_type r = 1; r < nR; ++r) {
                value_type dist = d2(nC, a[r], b[r]);
                maxDist = std::max(maxDist, dist);
            }

            return maxDist;
        }

        /**
         * @brief Finds both minimum and maximum L2 distances between corresponding rows
         *
         * @tparam T Element type for distances and first matrix
         * @tparam U Second matrix element type
         * @param minL2 [out] Receives the minimum squared distance
         * @param maxL2 [out] Receives the maximum squared distance
         * @param a First matrix
         * @param b Second matrix
         */
        template <class T, class U>
        inline void L2rows(T& minL2, T& maxL2,
            const mz::Matrix<T>& a,
            const mz::Matrix<U>& b) {
            using value_type = typename mz::Matrix<T>::value_type;

            size_type nR = a.nrows();
            size_type nC = a.ncols();

            if (nR != b.nrows() || nC != b.ncols()) {
                minL2 = std::numeric_limits<T>::max();
                maxL2 = std::numeric_limits<T>::lowest();
                return;
            }

            if (nR == 0 || nC == 0) {
                minL2 = maxL2 = value_type(0);
                return;
            }

            // Initialize with first row distance
            value_type firstDist = d2(nC, a[0], b[0]);
            minL2 = maxL2 = firstDist;

            // Process remaining rows
            for (size_type r = 1; r < nR; ++r) {
                value_type dist = d2(nC, a[r], b[r]);
                minL2 = std::min(minL2, dist);
                maxL2 = std::max(maxL2, dist);
            }
        }

        //---------------------------------------------------------------------
        // Summation Operations
        //---------------------------------------------------------------------

        /**
         * @brief Computes sum of matrix elements along a specified axis for floating-point types
         *
         * @tparam T Floating-point element type
         * @param M Input matrix
         * @param axis 0 for column sums (sum along rows), 1 for row sums (sum along columns)
         * @return Vector of sums
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template<mz::Floating T>
        mz::Vector<T> sum(const mz::Matrix<T>& M, int axis) {
            if (axis == 0) {
                // Sum along rows (returns column sums)
                size_type numCols = M.ncols();
                size_type numRows = M.nrows();
                mz::Vector<T> result(numCols, T(0));

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    for (size_type c = 0; c < numCols; ++c) {
                        result[c] += row[c];
                    }
                }
                return result;
            }
            else if (axis == 1) {
                // Sum along columns (returns row sums)
                size_type numRows = M.nrows();
                size_type numCols = M.ncols();
                mz::Vector<T> result(numRows);

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    T sum = T(0);
                    for (size_type c = 0; c < numCols; ++c) {
                        sum += row[c];
                    }
                    result[r] = sum;
                }
                return result;
            }
            else {
                throw std::invalid_argument("sum: axis must be 0 or 1");
            }
        }

        /**
         * @brief Computes sum of matrix elements along a specified axis for integral types
         *
         * @tparam U Result element type (integral)
         * @tparam T Matrix element type (integral)
         * @param M Input matrix
         * @param axis 0 for column sums, 1 for row sums
         * @return Vector of sums
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template<std::integral U, std::integral T>
        mz::Vector<U> sum(const mz::Matrix<T>& M, int axis) {
            if (axis == 0) {
                // Sum along rows (returns column sums)
                size_type numCols = M.ncols();
                size_type numRows = M.nrows();
                mz::Vector<U> result(numCols, U(0));

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    for (size_type c = 0; c < numCols; ++c) {
                        result[c] += static_cast<U>(row[c]);
                    }
                }
                return result;
            }
            else if (axis == 1) {
                // Sum along columns (returns row sums)
                size_type numRows = M.nrows();
                size_type numCols = M.ncols();
                mz::Vector<U> result(numRows);

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    U sum = U(0);
                    for (size_type c = 0; c < numCols; ++c) {
                        sum += static_cast<U>(row[c]);
                    }
                    result[r] = sum;
                }
                return result;
            }
            else {
                throw std::invalid_argument("sum: axis must be 0 or 1");
            }
        }

        //---------------------------------------------------------------------
        // Logical Operations
        //---------------------------------------------------------------------

        /**
         * @brief Checks if any element in each row/column is non-zero
         *
         * @tparam T Matrix element type
         * @param M Input matrix
         * @param axis 0 for columns, 1 for rows
         * @return Vector of boolean results
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template <typename T>
        mz::Vector<bool> any(const mz::Matrix<T>& M, int axis)
        {
            constexpr T zero = T(0);

            if (axis == 0) {
                // Check columns
                size_type numCols = M.ncols();
                size_type numRows = M.nrows();
                mz::Vector<bool> result(numCols, false);

                for (size_type c = 0; c < numCols; ++c) {
                    for (size_type r = 0; r < numRows; ++r) {
                        if (M(r, c) != zero) {
                            result[c] = true;
                            break;
                        }
                    }
                }
                return result;
            }
            else if (axis == 1) {
                // Check rows
                size_type numRows = M.nrows();
                size_type numCols = M.ncols();
                mz::Vector<bool> result(numRows, false);

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    for (size_type c = 0; c < numCols; ++c) {
                        if (row[c] != zero) {
                            result[r] = true;
                            break;
                        }
                    }
                }
                return result;
            }
            else {
                throw std::invalid_argument("any: axis must be 0 or 1");
            }
        }

        /**
         * @brief Checks if all elements in each row/column are non-zero
         *
         * @tparam T Matrix element type
         * @param M Input matrix
         * @param axis 0 for columns, 1 for rows
         * @return Vector of boolean results
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template <typename T>
        mz::Vector<bool> all(const mz::Matrix<T>& M, int axis)
        {
            constexpr T zero = T(0);

            if (axis == 0) {
                // Check columns
                size_type numCols = M.ncols();
                size_type numRows = M.nrows();
                mz::Vector<bool> result(numCols, true);

                for (size_type c = 0; c < numCols; ++c) {
                    for (size_type r = 0; r < numRows; ++r) {
                        if (M(r, c) == zero) {
                            result[c] = false;
                            break;
                        }
                    }
                }
                return result;
            }
            else if (axis == 1) {
                // Check rows
                size_type numRows = M.nrows();
                size_type numCols = M.ncols();
                mz::Vector<bool> result(numRows, true);

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    for (size_type c = 0; c < numCols; ++c) {
                        if (row[c] == zero) {
                            result[r] = false;
                            break;
                        }
                    }
                }
                return result;
            }
            else {
                throw std::invalid_argument("all: axis must be 0 or 1");
            }
        }

        /**
         * @brief Checks if some (but not all) elements in each row/column are non-zero
         *
         * @tparam T Matrix element type
         * @param M Input matrix
         * @param axis 0 for columns, 1 for rows
         * @return Vector of boolean results
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template <typename T>
        mz::Vector<bool> some(const mz::Matrix<T>& M, int axis)
        {
            constexpr T zero = T(0);

            if (axis == 0) {
                // Check columns
                size_type numCols = M.ncols();
                size_type numRows = M.nrows();
                mz::Vector<bool> result(numCols);

                for (size_type c = 0; c < numCols; ++c) {
                    size_type zeroCount = 0;
                    for (size_type r = 0; r < numRows; ++r) {
                        if (M(r, c) == zero) {
                            zeroCount++;
                        }
                    }
                    // Some but not all elements are zero
                    result[c] = (zeroCount > 0 && zeroCount < numRows);
                }
                return result;
            }
            else if (axis == 1) {
                // Check rows
                size_type numRows = M.nrows();
                size_type numCols = M.ncols();
                mz::Vector<bool> result(numRows);

                for (size_type r = 0; r < numRows; ++r) {
                    const auto row = M[r];
                    size_type zeroCount = 0;
                    for (size_type c = 0; c < numCols; ++c) {
                        if (row[c] == zero) {
                            zeroCount++;
                        }
                    }
                    // Some but not all elements are zero
                    result[r] = (zeroCount > 0 && zeroCount < numCols);
                }
                return result;
            }
            else {
                throw std::invalid_argument("some: axis must be 0 or 1");
            }
        }

        //---------------------------------------------------------------------
        // Mean/Average Operations
        //---------------------------------------------------------------------

        /**
         * @brief Computes mean of matrix elements along a specified axis
         *
         * @tparam T Matrix element type (must be floating point)
         * @param M Input matrix
         * @param axis 0 for column means, 1 for row means
         * @return Vector of mean values
         * @throws std::invalid_argument if axis is not 0 or 1
         */
        template<mz::Floating T>
        mz::Vector<T> mean(const mz::Matrix<T>& M, int axis) {
            size_type numRows = M.nrows();
            size_type numCols = M.ncols();

            if (axis == 0) {
                // Column means
                if (numRows == 0) {
                    return mz::Vector<T>(numCols, std::numeric_limits<T>::quiet_NaN());
                }

                mz::Vector<T> sums = sum<T>(M, 0);
                for (size_type c = 0; c < numCols; ++c) {
                    sums[c] /= static_cast<T>(numRows);
                }
                return sums;
            }
            else if (axis == 1) {
                // Row means
                if (numCols == 0) {
                    return mz::Vector<T>(numRows, std::numeric_limits<T>::quiet_NaN());
                }

                mz::Vector<T> sums = sum<T>(M, 1);
                for (size_type r = 0; r < numRows; ++r) {
                    sums[r] /= static_cast<T>(numCols);
                }
                return sums;
            }
            else {
                throw std::invalid_argument("mean: axis must be 0 or 1");
            }
        }

        /**
         * @brief Computes overall mean of all matrix elements
         *
         * @tparam T Matrix element type (must be floating point)
         * @param M Input matrix
         * @return Mean value of all elements, or NaN if matrix is empty
         */
        template<mz::Floating T>
        T mean(const mz::Matrix<T>& M) {
            size_type numRows = M.nrows();
            size_type numCols = M.ncols();
            size_type numElements = numRows * numCols;

            if (numElements == 0) {
                return std::numeric_limits<T>::quiet_NaN();
            }

            T sum = T(0);
            for (size_type r = 0; r < numRows; ++r) {
                const auto row = M[r];
                for (size_type c = 0; c < numCols; ++c) {
                    sum += row[c];
                }
            }

            return sum / static_cast<T>(numElements);
        }

    } // namespace mat
} // namespace mz

#endif // ZMAT_STATS_FILE
#endif // ZMAT_HEADER_FILE
