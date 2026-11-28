/**
 * A collection of commonly used data types throughout this project.
 */
#pragma once
#include <iomanip>
#include <vector>
#include <iostream>
#include <sstream>

namespace csc485b {
namespace a3      {

    // need custom struct to overtload == for fastest comparisons
// May adjust what the actual size is, so template
template<typename T>
struct matrix{
    std::vector<T> data;
    std::size_t rows;
    std::size_t cols;
    // constructors
    matrix() = default;
    matrix(std::size_t rows, std::size_t cols) : rows(rows), cols(cols), data(rows * cols) {}  

    // Indexing operator for row-major access
    T & operator()(std::size_t row, std::size_t col) {
        return data[row * cols + col];
    } // const version to avoid read errors on const matrix, probably will not need this?
    const T & operator()(std::size_t row, std::size_t col) const {
        return data[row * cols + col];
    }
    // size in bytes number of elements & bytes 
    std::size_t size() const {
        return rows * cols;
    }
    std::size_t bytes() const {
        return size() * sizeof(T);
    }
};

template <typename T>
bool operator == (matrix<T> const & leftSide,  matrix<T> const & rightSide) {\
    // early return for size mismatch
    if(leftSide.rows != rightSide.rows || leftSide.cols != rightSide.cols) {
        return false;
    }
    // elementwise comparison. There is probably a faster way of doing this. Meh? Not clocked.
    for(std::size_t i = 0; i < leftSide.size(); i++) {
        if(leftSide.data[i] != rightSide.data[i]) {
            return false;
        }
    }
    return true;
}
// print overload for nice format
template <typename T>
std::ostream & operator<<(std::ostream & os, matrix<T> const & mat){
    // format every element: stream to string.
    std::vector<std::string> cells(mat.size());
    std::size_t width = 1;
    for(std::size_t i = 0; i < mat.size(); i++) {
        std::ostringstream s_stream;
        s_stream << static_cast<float>(mat.data[i]);
        cells[i] = s_stream.str();
        width = std::max(width, cells[i].size()); // Set width to max width of any element.
    }
    // print each row with padding
    os << mat.rows << "x" << mat.cols << "\n";
    for(std::size_t row = 0; row < mat.rows; row++){
        os << "[";
        for(std::size_t col = 0; col < mat.cols; col++){
            os << " " << std::setw(static_cast<int>(width)) << cells[row * mat.cols + col];
        }
        os << " ]\n";
    }
    return os;
}  


} // namespace a3
} // namespace csc485b
