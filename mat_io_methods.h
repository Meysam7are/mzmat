/**
 * @brief Matrix implementation for scientific computing
 *
 * @copyright Copyright (c) 2022-2025 Meysam Zare
 * @license MIT License
 */

#ifdef ZMAT_HEADER_FILE
#ifndef MAT_IO_METHODS_FILE
#define MAT_IO_METHODS_FILE

public:
    //---------------------------------------------------------------------
    // Text Representation Methods
    //---------------------------------------------------------------------

    /**
     * @brief Generates a summary report of the matrix dimensions and properties
     *
     * Creates a formatted string with information about the matrix dimensions,
     * row length, capacity, and sharing status.
     *
     * @return String containing the matrix summary
     */
    std::string report() const noexcept {
        return std::format(
            "\n#Rows:    {}"
            "\n#Columns: {}"
            "\n#LenRows: {}"
            "\nCapacity: {}"
            "\n#Shares:  {}",
            m_nRow, m_nCol, m_rLen, m_cap, nshares());
    }

    /**
     * @brief Returns a compact representation of the matrix dimensions
     *
     * @return String in format "(rows,columns)"
     */
    std::string shape() const noexcept {
        return std::format("({},{})", m_nRow, m_nCol);
    }

    /**
     * @brief Generates a complete string representation of the matrix
     *
     * Creates a formatted string containing the matrix dimensions and all elements.
     * Each row is enclosed in square brackets with comma-separated values.
     *
     * @return String representation of the entire matrix
     */
    std::string string() const noexcept
    {
        std::vector<char> buffer;
        // Reserve estimated space to avoid frequent reallocations
        buffer.reserve(64 + m_nRow * m_nCol * 8);

        // Add header with matrix dimensions and properties
        format_to(buffer, "Matrix[{}:{}] LenRow:{} Capacity:{} #Shares:{}",
            m_nRow, m_nCol, m_rLen, m_cap, nshares());

        // Add matrix elements, row by row
        if (m_nRow > 0 && m_nCol > 0)
        {
            for (size_type r = 0; r < m_nRow; r++) {
                const_pointer row = operator[](r);

                // Format the first element in the row
                format_to(buffer, "\n[{}", row[0]);

                // Format remaining elements with comma separators
                for (size_type c = 1; c < m_nCol; c++) {
                    format_to(buffer, ",{}", row[c]);
                }
                buffer.push_back(']');
            }
        }

        return std::string(buffer.begin(), buffer.end());
    }

    /**
     * @brief Displays the matrix content to an output stream
     *
     * Formats the matrix with row indices and outputs to the provided stream.
     *
     * @param os Output stream to write to
     * @return Reference to the output stream
     */
    std::ostream& display(std::ostream& os) const
        requires requires (std::ostream& os, T const& t) { os << t; }
    {
        // Calculate width needed for row indices
        size_type indexWidth = 1;
        if (m_nRow > 0) {
            indexWidth = static_cast<size_type>(std::log10(m_nRow)) + 1;
        }

        // Output header information
        os << "\n#R=" << m_nRow << " len(R)=" << m_rLen
            << " #C=" << m_nCol << "  #shares=" << nshares() << "\n";

        // Output each row with its index
        for (size_type r = 0; r < m_nRow; r++) {
            os << std::setw(indexWidth) << r << " [";

            if (m_nCol > 0) {
                const_pointer row = operator[](r);

                // Handle the first element with appropriate type casting
                if constexpr (std::is_integral_v<T>) {
                    if constexpr (std::is_signed_v<T>) {
                        os << static_cast<long long>(row[0]);
                    }
                    else {
                        os << static_cast<unsigned long long>(row[0]);
                    }
                }
                else {
                    os << row[0];
                }

                // Handle remaining elements with commas
                for (size_type c = 1; c < m_nCol; c++) {
                    if constexpr (std::is_integral_v<T>) {
                        if constexpr (std::is_signed_v<T>) {
                            os << "," << static_cast<long long>(row[c]);
                        }
                        else {
                            os << "," << static_cast<unsigned long long>(row[c]);
                        }
                    }
                    else {
                        os << "," << row[c];
                    }
                }
            }
            os << "]\n";
        }
        return os;
    }

    //---------------------------------------------------------------------
    // Binary Serialization Methods
    //---------------------------------------------------------------------

    /**
     * @brief Saves matrix to a stream without encoding labels
     *
     * Writes matrix dimensions followed by all elements row by row.
     *
     * @param stream Output stream to write to
     */
    void save2(mz::Stream& stream) const noexcept {
        // Write dimensions
        stream << m_nRow << m_nCol;

        // Write matrix data row by row
        if (m_nRow > 0 && m_nCol > 0) {
            for (size_type r = 0; r < m_nRow; r++) {
                stream.write(operator[](r), m_nCol);
            }
        }
    }

    /**
     * @brief Loads matrix from a stream without encoding labels
     *
     * Reads matrix dimensions and then all elements row by row.
     *
     * @param stream Input stream to read from
     */
    void load2(mz::Stream& stream) noexcept {
        // Read dimensions
        size_type numRows, numCols;
        stream >> numRows;
        stream >> numCols;

        // Resize matrix to match the loaded dimensions
        resize(numRows, numCols);

        // Read matrix data row by row
        if (numRows > 0 && numCols > 0) {
            for (size_type r = 0; r < m_nRow; r++) {
                stream.read(operator[](r), m_nCol);
            }
        }
    }

    /**
     * @brief Saves matrix to a stream with encoding labels for type safety
     *
     * Writes encoding labels before and after the matrix data to validate
     * the data structure during deserialization.
     *
     * @param stream Output stream to write to
     * @param encoding Type identifier for the matrix (default: 0)
     */
    void save3(mz::Stream& stream, uint64_t encoding = 0) const noexcept {
        // Write opening label
        stream.write_label(encoding);

        // Write dimensions
        stream << m_nRow << m_nCol;

        // Write matrix data row by row
        if (m_nRow > 0 && m_nCol > 0) {
            for (size_type r = 0; r < m_nRow; r++) {
                stream.write(operator[](r), m_nCol);
            }
        }

        // Write closing label
        stream.write_label(encoding);
    }

    /**
     * @brief Loads matrix from a stream with encoding label validation
     *
     * Reads and validates encoding labels before and after the matrix data
     * to ensure type safety and data integrity.
     *
     * @param stream Input stream to read from
     * @param encoding Expected type identifier for the matrix (default: 0)
     * @return true if encoding mismatch occurred, false on successful load
     */
    bool load3(mz::Stream& stream, uint64_t encoding = 0) noexcept {
        // Check opening label
        if (stream.read_label(encoding)) {
            return true; // Label mismatch
        }

        // Read dimensions
        size_type numRows, numCols;
        stream >> numRows;
        stream >> numCols;

        // Resize matrix to match the loaded dimensions
        resize(numRows, numCols);

        // Read matrix data row by row
        if (numRows > 0 && numCols > 0) {
            for (size_type r = 0; r < m_nRow; r++) {
                stream.read(operator[](r), m_nCol);
            }
        }

        // Check closing label
        if (stream.read_label(encoding)) {
            return true; // Label mismatch
        }

        return false; // Successfully loaded
    }

#endif // MAT_IO_METHODS_FILE
#endif // MZ_MAT_HEADER_FILE