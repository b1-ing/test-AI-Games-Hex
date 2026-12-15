#pragma once
#include <cstdint>
#include <vector>

#include "hex.hpp"

namespace hex {

    struct Node {
        int    visit_count = 0;
        int8_t to_play     = -1;
        double prior;
        double value_sum   = 0;
        int    action      = -1;
        std::vector<Node> children;

        explicit Node(double prior_, int action_ = -1) : prior{prior_}, action{action_} {}

        bool   expanded() const { return !children.empty(); }
        double value() const    { return visit_count == 0 ? 0.0 : value_sum / visit_count; }
    };

    struct Config {
        double c_base       = 19652.0;
        double c_init       = 1.25;
        double virtual_loss = 1.0;
    };

    double ucb_score(const Config& cfg, const Node& parent, const Node& child);
    Node*  select_child(const Config& cfg, Node& node);
    void   expand(Node& node, const Hex& game, const float* policy);
    void   backpropagate(const std::vector<Node*>& search_path, double value);
    void   apply_virtual_loss(const Config& cfg, const std::vector<Node*>& path, int sign);

    //handing control over to python means we need to store some state
    //wrapping mcts in a class lets us do that
    class MCTS {
        public:
            explicit MCTS(Config cfg = Config());

            void reset(const Hex& game);
            bool advance(int row, int col);
            int  select_leaves(int batch_size, int num_simulations);
            void backup(const float* policies, const float* values, int n);
            bool add_root_noise(const float* noise, double frac);
            int  best_action() const;
            std::vector<int> visit_counts() const;
            int  simulations_done() const { return done_; }
            void write_batch(int8_t* boards, int8_t* players) const;

        private:
            struct Pending {
                std::vector<Node*> path;
                Hex game;
            };

            bool is_pending(const Node* node) const;

            Config cfg_;
            Node root_;
            Hex game_;
            int done_ = 0;
            std::vector<Pending> pending_;
            bool root_pending_ = false;
};

}  // namespace hex