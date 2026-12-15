#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <stdexcept>

#include "hex.hpp"
#include "mcts.hpp"



namespace py = pybind11;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Int8Array  = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;


static const int8_t* board_ptr(const Int8Array& board) {
    if (board.ndim() != 2 || board.shape(0) != hex::SIZE || board.shape(1) != hex::SIZE)
        throw std::invalid_argument("board must have shape (11, 11)");
    return board.data();
}

PYBIND11_MODULE(hexmcts, m) {
    m.attr("SIZE")  = hex::SIZE;
    m.attr("EMPTY") = hex::EMPTY;
    m.attr("RED")   = hex::RED;
    m.attr("BLUE")  = hex::BLUE;

    //CLASS FOR TESTING - TODO REMOVE FOR SUBMISSION
    py::class_<hex::Hex>(m, "Hex")
        .def(py::init<>())
        .def_static("from_board", [](const Int8Array& board, int current_player) {
            return hex::Hex::from_board(board_ptr(board), current_player);
            }, py::arg("board"), py::arg("current_player"))
            .def("make_move", [](hex::Hex& g, int r, int c) { g.make_move(r, c); })
        
        .def("is_valid_move", &hex::Hex::is_valid_move)
        .def("clone", [](const hex::Hex& g) { return hex::Hex(g); })
        .def_readwrite("current_player", &hex::Hex::current_player)
        .def_readonly("winner", &hex::Hex::winner)
        .def_readonly("number_of_moves", &hex::Hex::number_of_moves)
        .def_property_readonly("board", [](const hex::Hex& g) {
            Int8Array a({hex::SIZE, hex::SIZE});
            std::copy(g.board.begin(), g.board.end(), a.mutable_data());
            return a;
        });

    py::class_<hex::MCTS>(m, "MCTS")
        .def(py::init([](double c_base, double c_init, double virtual_loss) {
                return hex::MCTS(hex::Config{c_base, c_init, virtual_loss});
                }),
            py::arg("c_base") = 19652.0, py::arg("c_init") = 1.25, py::arg("virtual_loss") = 1.0)

        .def("reset", [](hex::MCTS& t, const Int8Array& board, int current_player) {
                t.reset(hex::Hex::from_board(board_ptr(board), current_player));
            }, py::arg("board"), py::arg("current_player"))

        .def("advance", &hex::MCTS::advance, py::arg("row"), py::arg("col"))

        .def("select_leaves", [](hex::MCTS& t, int batch_size, int num_simulations) {
                int n;
                {
                    py::gil_scoped_release release;
                    n = t.select_leaves(batch_size, num_simulations);
                }
                Int8Array boards({n, hex::SIZE, hex::SIZE});
                Int8Array players(n);
                t.write_batch(boards.mutable_data(), players.mutable_data());
                return py::make_tuple(boards, players);
            }, py::arg("batch_size"), py::arg("num_simulations"))

        .def("backup", [](hex::MCTS& t, const FloatArray& policies, const FloatArray& values) {
                 const int n = static_cast<int>(values.size());
                 if (policies.ndim() != 2 || policies.shape(0) != n || policies.shape(1) != hex::CELLS)
                     throw std::invalid_argument("policies must have shape (n, 121)");
                 const float* p = policies.data();
                 const float* v = values.data();
                 py::gil_scoped_release release;
                 t.backup(p, v, n);
             }, py::arg("policies"), py::arg("values"))

        .def_property_readonly("simulations_done", &hex::MCTS::simulations_done)

        .def("add_root_noise", [](hex::MCTS& t, const FloatArray& noise, double frac) {
                 if (noise.ndim() != 1 || noise.shape(0) != hex::CELLS)
                     throw std::invalid_argument("noise must have shape (121,)");
                 return t.add_root_noise(noise.data(), frac);
             }, py::arg("noise"), py::arg("frac"))

        .def("best_action", [](const hex::MCTS& t) {
                 const int a = t.best_action();
                 return py::make_tuple(a / hex::SIZE, a % hex::SIZE);
             })

        .def("visit_counts", [](const hex::MCTS& t) {
                 auto v = t.visit_counts();
                 py::array_t<int32_t> a(hex::CELLS);
                 std::copy(v.begin(), v.end(), a.mutable_data());
                 return a;
             });
}

