import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ArrowStyle

def add_box(ax, xy, width, height, text, fc="#e0f7fa", ec="#006064", fontsize=10):
    box = FancyBboxPatch(
        xy, width, height,
        boxstyle="round,pad=0.02",
        fc=fc, ec=ec, lw=1.5
    )
    ax.add_patch(box)
    ax.text(xy[0] + width/2, xy[1] + height/2, text, ha='center', va='center', fontsize=fontsize)

def add_arrow(ax, start, end):
    ax.annotate("",
                xy=end, xycoords='data',
                xytext=start, textcoords='data',
                arrowprops=dict(arrowstyle=ArrowStyle("Simple", head_width=1, head_length=2),
                                color="#004d40", lw=1.5))

def draw_memory_retrieval():
    fig, ax = plt.subplots(figsize=(9,5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    add_box(ax, (0.5, 4), 2.5, 1, "New Query Q\n(Embed: f(Q))", fc="#f1f8e9", ec="#33691e")
    add_box(ax, (4, 4), 3, 1.5, "Memory DB\n(f(Q_i), T_i)\nPast Successful Cases", fc="#fff3e0", ec="#e65100")
    add_box(ax, (4, 2), 3, 1, "Similarity Search\n(MIPS / FAISS)", fc="#ede7f6", ec="#4527a0")
    add_box(ax, (7.5, 3), 2, 1, "Retrieved Team\nStructure T*", fc="#ffebee", ec="#b71c1c")
    add_box(ax, (7.5, 1), 2, 1, "Cold-start:\nRule-based Team", fc="#e0f7fa", ec="#006064")

    add_arrow(ax, (3, 4.5), (4, 4.5))
    add_arrow(ax, (5.5, 4), (5.5, 3))
    add_arrow(ax, (7, 3.5), (7.5, 3.5))
    add_arrow(ax, (7, 2.5), (7.5, 1.5))

    plt.tight_layout()
    return fig

def draw_cocoa():
    fig, ax = plt.subplots(figsize=(10,5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    add_box(ax, (0.5, 4), 2.5, 1, "Agents' Statements\n(All)", fc="#f1f8e9", ec="#33691e")
    add_box(ax, (3.5, 4), 2.5, 1, "Full Response A\n(With All Statements)", fc="#fff3e0", ec="#e65100")
    add_box(ax, (3.5, 2.5), 2.5, 1, "Counterfactual A_i\n(Remove Statement i)", fc="#ede7f6", ec="#4527a0")
    add_box(ax, (6.5, 3.5), 3, 1, "Similarity to Ground Truth\nImpact_i = sim(A, Agt) - sim(A_i, Agt)", fc="#ffebee", ec="#b71c1c")
    add_box(ax, (10, 3.5), 2, 1, "Impact Weights\nw_i", fc="#e0f7fa", ec="#006064")
    add_box(ax, (10, 1.5), 2, 1, "Weighted Voting\nFinal Answer", fc="#e8eaf6", ec="#1a237e")

    add_arrow(ax, (3, 4.5), (3.5, 4.5))
    add_arrow(ax, (3, 3), (3.5, 3))
    add_arrow(ax, (6, 4.5), (6.5, 4))
    add_arrow(ax, (6, 3), (6.5, 4))
    add_arrow(ax, (9.5, 4), (10, 4))
    add_arrow(ax, (11, 3.5), (11, 2.5))

    plt.tight_layout()
    return fig

def draw_reward():
    fig, ax = plt.subplots(figsize=(9,5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    add_box(ax, (1, 5), 2, 1, "Accuracy", fc="#f1f8e9", ec="#33691e")
    add_box(ax, (1, 3), 2, 1, "ΔEntropy\n(H0 - Ht)", fc="#fff3e0", ec="#e65100")
    add_box(ax, (1, 1), 2, 1, "Turns\n(# Rounds)", fc="#ffebee", ec="#b71c1c")

    add_box(ax, (4, 3), 2.5, 1.2, "Reward Function\nR = α⋅Acc + β⋅ΔEntropy - γ⋅Turns", fc="#ede7f6", ec="#4527a0")
    add_box(ax, (7.5, 3), 2, 1, "Controller:\nAdjust Priority,\nEarly Stop", fc="#e0f7fa", ec="#006064")

    add_arrow(ax, (3, 5.5), (4, 3.8))
    add_arrow(ax, (3, 3.5), (4, 3.6))
    add_arrow(ax, (3, 1.5), (4, 3.2))
    add_arrow(ax, (6.5, 3.6), (7.5, 3.5))

    plt.tight_layout()
    return fig

# Generate all three figures
fig_mem = draw_memory_retrieval()
fig_cocoa = draw_cocoa()
fig_reward = draw_reward()

plt.show()
