"""
Generates the two architecture diagrams used in Chapter 3 of the thesis.

Two figures are produced:

    mae_core_architecture.png   -- Figure 3.3: the per-step model viewed
                                   spatially (the dual-stream forward pass
                                   for a single image at a single time step).
                                   Referenced in §3.2.
    mae_temporal_macro.png      -- Figure 3.4: the three-step CLEM training
                                   loop unrolled in time, with cross-temporal
                                   edges showing how Step 1's no-learn loss
                                   becomes Step 3's L_imp denominator, how
                                   Step 2's final z conditions both Step 3
                                   streams, and how that same z is the
                                   reconstruction target.
                                   Referenced in §3.3.

The visual language of both diagrams is aligned with the high-level master
diagram in §3.2 (Figure 3.2), so a reader can follow each component across
the three figures by its color and shape:

    Encoder        -- pink, trapezoid narrowing downward (compression)
    Decoder        -- dark blue, trapezoid widening downward (expansion)
    Classifier     -- olive green, trapezoid narrowing downward
    Learning block -- yellow, hexagon
    Latent z       -- sky blue, rounded rectangle
    True label     -- lavender, rounded rectangle
    Image          -- pale blue, rectangle
    Loss           -- light purple, rounded rectangle (not in master)
    Patchify /     -- neutral light grey, rounded rectangle (not in master,
    Masking           these are data-prep steps)

Labels follow the notation of Chapter 3:
    z              -- the latent embedding (the code's variable is `z`)
    Learning block -- the recurrent update MLP (the code's `learning_block`)
    L_nl, L_cls, L_aux,
    L_img, L_imp   -- the loss terms of §3.4

The loss subscript L_aux is retained for continuity with the thesis,
which keeps the historical name in equations even though the quantity
being reconstructed is the latent embedding z; see §3.4.
"""

from graphviz import Digraph


# ============================================================
# VISUAL LANGUAGE
# Colors picked to align with the high-level master diagram of §3.2.
# Shapes encode the role of each module:
#   invtrapezium = data-compressing module (encoder, classifier)
#   trapezium    = data-expanding module (decoder)
#   hexagon      = the Learning block (distinguished from static modules)
#   rounded box  = state / label / loss / data-prep
#   plain box    = image (no rounding, to read as a "picture")
# ============================================================

# Saturated colors for architectural modules
COLOR_ENCODER       = '#F699BC'  # pink
COLOR_DECODER       = '#6891C7'  # dark blue (uses white text for contrast)
COLOR_CLASSIFIER    = '#95C530'  # olive green
COLOR_LEARNING      = '#F5DA1B'  # yellow

# Lighter colors for state, labels, and auxiliary nodes
COLOR_LATENT_Z      = '#A8D8EA'  # sky blue (the latent embedding itself)
COLOR_TRUE_LABEL    = '#C6B5E0'  # lavender (external label input)
COLOR_IMAGE         = '#E8F0FE'  # pale blue (image data)
COLOR_LOSS          = '#F3E8FD'  # light purple (loss terms)
COLOR_DATA_OP       = '#F0F0F0'  # neutral grey (patchify, masking, etc.)


def _apply_common_styling(dot, nodesep='0.5', ranksep='0.6'):
    """Apply the styling shared by both diagrams. Layout spacing differs
    between the two, so nodesep/ranksep are passed by the caller. Per-node
    shape, color, and style overrides are applied at each node-creation
    site rather than as a global default, since the palette is varied."""
    dot.attr(rankdir='TB', splines='spline', fontname='Helvetica',
             nodesep=nodesep, ranksep=ranksep)
    dot.attr('node', fontname='Helvetica-Bold', fontsize='20', margin='0.2')
    dot.attr('edge', fontname='Helvetica', fontsize='20', color='#555555')


# ============================================================
# NODE FACTORIES
# Each factory below produces a node with the right combination of
# shape, fill, and text color for one of the master diagram's roles.
# Calling these instead of raw dot.node() keeps the visual language
# consistent and makes it trivial to retune the palette in one place.
# ============================================================

def _encoder_node(graph, name, label):
    """Encoder: pink trapezoid narrowing downward (compression metaphor)."""
    graph.node(name, label, shape='invtrapezium', style='filled',
               fillcolor=COLOR_ENCODER)


def _decoder_node(graph, name, label):
    """Decoder: dark blue trapezoid widening downward (expansion metaphor).
    White text for contrast against the dark fill."""
    graph.node(name, label, shape='trapezium', style='filled',
               fillcolor=COLOR_DECODER, fontcolor='white')


def _classifier_node(graph, name, label):
    """Classifier: olive-green trapezoid narrowing downward."""
    graph.node(name, label, shape='invtrapezium', style='filled',
               fillcolor=COLOR_CLASSIFIER)


def _learning_node(graph, name, label):
    """Learning block: yellow hexagon (the recurrent update module is
    distinguished from the static encoder/decoder/classifier by shape)."""
    graph.node(name, label, shape='hexagon', style='filled',
               fillcolor=COLOR_LEARNING)


def _latent_node(graph, name, label):
    """Latent embedding z: sky-blue rounded rectangle."""
    graph.node(name, label, shape='box', style='rounded,filled',
               fillcolor=COLOR_LATENT_Z)


def _true_label_node(graph, name, label):
    """External label input: lavender rounded rectangle."""
    graph.node(name, label, shape='box', style='rounded,filled',
               fillcolor=COLOR_TRUE_LABEL)


def _image_node(graph, name, label):
    """Image input/output: pale-blue rectangle (no rounding so it reads
    like a 'picture' rather than a state/computed quantity)."""
    graph.node(name, label, shape='box', style='filled',
               fillcolor=COLOR_IMAGE)


def _loss_node(graph, name, label):
    """Loss term: light-purple rounded rectangle (not present in the master
    diagram; chosen to avoid collision with any of the master's colors)."""
    graph.node(name, label, shape='box', style='rounded,filled',
               fillcolor=COLOR_LOSS)


def _data_op_node(graph, name, label):
    """Data-prep step (patchify, masking): neutral light-grey rounded
    rectangle. These steps are not present in the master diagram; the
    neutral fill marks them as transformations of the input rather than
    weighted modules."""
    graph.node(name, label, shape='box', style='rounded,filled',
               fillcolor=COLOR_DATA_OP)


# ============================================================
# DIAGRAM 1: THE PER-STEP DUAL-STREAM MODEL (§3.2, Figure 3.3)
# ============================================================

def generate_core_diagram():
    """Render mae_core_architecture.png: the spatial structure of the
    per-step model. Shows the patchification, the z-token injection into
    both encoder streams, the masked vs. unmasked split, the decoder
    predicting both patches and z, and the classifier reading from the
    50/50 readout mixture (CLS output + mean of patch outputs)."""
    dot = Digraph(name="CLEM_Per_Step_Spatial", format="png")
    _apply_common_styling(dot, nodesep='0.8', ranksep='0.8')

    # Inputs: image and prior latent embedding z_{t-1}
    with dot.subgraph() as top:
        top.attr(rank='same')
        _image_node(top, 'Image', 'Input Image')
        _latent_node(top, 'Aux', 'Prior Latent z\n(z-token)')

    _data_op_node(dot, 'Patchify', 'Patchify + Positional Embedding')

    # The dual-stream split
    with dot.subgraph(name='cluster_streams') as streams:
        streams.attr(style='dashed', color='gray',
                     label='Dual Stream Forward Pass',
                     fontname='Helvetica-Bold')

        # Unmasked stream (classification path)
        _image_node(streams, 'Unmasked', 'Full Unmasked Patches')
        _encoder_node(streams, 'EncClass', 'Shared Transformer Encoder')
        _classifier_node(streams, 'ClassHead', 'Classifier Head\n(MLP)')

        # Masked stream (reconstruction path)
        _data_op_node(streams, 'Masking', 'Random Masking\n(ratio = 0.50)')
        _encoder_node(streams, 'EncRec', 'Shared Transformer Encoder')
        _decoder_node(streams, 'Dec', 'Transformer Decoder')

    # Outputs
    with dot.subgraph() as bottom:
        bottom.attr(rank='same')
        _loss_node(bottom, 'OutLogits', 'Class Logits')
        _image_node(bottom, 'OutRec', 'Reconstructed Patches')
        _latent_node(bottom, 'OutAux', 'Predicted Latent z')

    # Routing
    dot.edge('Image', 'Patchify')
    dot.edge('Patchify', 'Unmasked')
    dot.edge('Patchify', 'Masking')

    # Classification stream
    dot.edge('Unmasked', 'EncClass')
    dot.edge('Aux', 'EncClass', label=' z-token')
    dot.edge('EncClass', 'ClassHead', label=' Readout (CLS + Patch Mean)')
    dot.edge('ClassHead', 'OutLogits')

    # Reconstruction stream
    dot.edge('Masking', 'EncRec')
    dot.edge('Aux', 'EncRec', label=' z-token')
    dot.edge('EncRec', 'Dec', label=' Enc Tokens + Mask Tokens')
    dot.edge('Dec', 'OutRec')
    dot.edge('Dec', 'OutAux')

    dot.render('mae_core_architecture', cleanup=True)
    print("Per-step spatial diagram saved to mae_core_architecture.png")


# ============================================================
# DIAGRAM 2: THE THREE-STEP TRAINING LOOP (§3.3, Figure 3.4)
# ============================================================

def generate_temporal_diagram():
    """Render mae_temporal_macro.png: the CLEM training loop unrolled in
    time. Three clusters (Step 1, Step 2, Step 3) plus three cross-cluster
    edges that carry the temporal dependencies (L_nl as L_imp denominator,
    final z as conditioning input to Step 3 encoders, final z as the
    reconstruction target)."""
    dot = Digraph(name="CLEM_Temporal_Unrolled", format="png")
    _apply_common_styling(dot, nodesep='0.5', ranksep='0.6')

    # ------------------------------------------------------------
    # STEP 1: zero-shot baseline (§3.3 Step 1)
    # ------------------------------------------------------------
    with dot.subgraph(name='cluster_step1') as c1:
        c1.attr(style='solid', color='black',
                label='Step 1: Zero-Shot Baseline Inference',
                fontname='Helvetica-Bold', fontsize='24')

        # Inputs
        _image_node(c1, 'TestImg0', 'Test Image\n(x_{T-1})')
        _latent_node(c1, 'AuxInit0', 'Initial Latent z\n(zeros)')

        # Operations
        _data_op_node(c1, 'Patch0', 'Patchify + Pos Embed')
        _encoder_node(c1, 'Enc0', 'Shared Transformer Encoder\n(Unmasked)')
        _classifier_node(c1, 'Class0', 'Shared Classifier Head')
        _loss_node(c1, 'NoLearnLoss', 'No-Learn Loss L_nl\n(Cross Entropy)')

        # Routing
        c1.edge('TestImg0', 'Patch0')
        c1.edge('Patch0', 'Enc0')
        c1.edge('AuxInit0', 'Enc0', label=' z-token')
        c1.edge('Enc0', 'Class0', label=' Readout (CLS + Patch Mean)')
        c1.edge('Class0', 'NoLearnLoss', label=' Logits vs True Label')

    # ------------------------------------------------------------
    # STEP 2: support-sequence loop (§3.3 Step 2)
    # ------------------------------------------------------------
    with dot.subgraph(name='cluster_step2') as c2:
        c2.attr(style='dashed', color='gray',
                label='Step 2: Support-Sequence Loop (runs T-1 times)',
                fontname='Helvetica-Bold', fontsize='24')

        # Inputs
        _image_node(c2, 'SeqImg1', 'Support Sequence\n(x_0 ... x_{T-2})')
        _true_label_node(c2, 'Labels1', 'Sequence Labels\n(one-hot)')
        _latent_node(c2, 'AuxInit1', 'Initial Latent z\n(zeros)')

        # Operations
        _data_op_node(c2, 'Patch1', 'Patchify + Pos Embed')
        _encoder_node(c2, 'Enc1', 'Shared Transformer Encoder\n(Unmasked)')
        _classifier_node(c2, 'Class1', 'Shared Classifier Head')
        _learning_node(c2, 'Learner', 'Learning Block\n(MLP)')
        _latent_node(c2, 'AuxUpdated', 'Updated Latent z')

        # Routing
        c2.edge('SeqImg1', 'Patch1')
        c2.edge('Patch1', 'Enc1')
        c2.edge('AuxInit1', 'Enc1', label=' Initial z-token')
        c2.edge('Enc1', 'Class1')
        c2.edge('Class1', 'Learner', label=' Softmax Output')
        c2.edge('Enc1', 'Learner', label=' CLS Output')
        c2.edge('Labels1', 'Learner', label=' True Label')
        c2.edge('Learner', 'AuxUpdated', label=' Next z')

        # Recurrent loopback: updated z is the input to the next step
        c2.edge('AuxUpdated:e', 'Enc1:e', style='dashed',
                label=' Recurrent Update')

    # ------------------------------------------------------------
    # STEP 3: final inference + dual stream (§3.3 Step 3)
    # ------------------------------------------------------------
    with dot.subgraph(name='cluster_step3') as c3:
        c3.attr(style='solid', color='black',
                label='Step 3: Final Inference and Evaluation',
                fontname='Helvetica-Bold', fontsize='24')

        # Inputs (visually duplicated to keep cross-cluster lines clean)
        _image_node(c3, 'TestImg2', 'Test Image\n(re-uses x_{T-1})')
        _data_op_node(c3, 'Patch2', 'Patchify + Pos Embed')

        # Stream A: reconstruction (masked path)
        _data_op_node(c3, 'Masking', 'Random Masking\n(ratio = 0.50)')
        _encoder_node(c3, 'Enc2A', 'Shared Transformer Encoder')
        _decoder_node(c3, 'Dec2A', 'Transformer Decoder')
        _loss_node(c3, 'LossImg', 'Image Loss L_img\n(MSE of Masked Patches)')
        _loss_node(c3, 'LossAux',
                   'Latent Reconstruction\nLoss L_aux (MSE)')

        # Stream B: classification (unmasked path)
        _encoder_node(c3, 'Enc2B', 'Shared Transformer Encoder\n(Unmasked)')
        _classifier_node(c3, 'Class2B', 'Shared Classifier Head')
        _loss_node(c3, 'LossClass',
                   'Classification Loss L_cls\n(Cross Entropy)')
        _loss_node(c3, 'LossLearn',
                   'Improvement Loss L_imp\n= L_cls / clip(L_nl)')

        # Routing inputs
        c3.edge('TestImg2', 'Patch2')

        # Routing stream A
        c3.edge('Patch2', 'Masking')
        c3.edge('Masking', 'Enc2A')
        c3.edge('Enc2A', 'Dec2A', label=' Enc Tokens + Mask Tokens')
        c3.edge('Dec2A', 'LossImg', label=' Reconstructed Patches')
        c3.edge('Dec2A', 'LossAux', label=' Predicted z')

        # Routing stream B
        c3.edge('Patch2', 'Enc2B')
        c3.edge('Enc2B', 'Class2B', label=' Readout (CLS + Patch Mean)')
        c3.edge('Class2B', 'LossClass', label=' Final Logits')
        c3.edge('LossClass', 'LossLearn', label=' Numerator')

    # ------------------------------------------------------------
    # Cross-temporal edges
    # ------------------------------------------------------------

    # (1) L_nl from Step 1 becomes the clipped denominator of L_imp in Step 3.
    dot.edge('NoLearnLoss', 'LossLearn',
             color='red', style='dashed', penwidth='2.0',
             label=' Clipped Denominator')

    # (2) Final z from Step 2 conditions both encoder streams in Step 3.
    dot.edge('AuxUpdated', 'Enc2A',
             color='#1a73e8', style='bold', penwidth='2.0',
             label=' Final z conditioning')
    dot.edge('AuxUpdated', 'Enc2B',
             color='#1a73e8', style='bold', penwidth='2.0',
             label=' Final z conditioning')

    # (3) Final z from Step 2 is also the MSE reconstruction target.
    dot.edge('AuxUpdated', 'LossAux',
             color='#1a73e8', style='dashed', penwidth='2.0',
             label=' Reconstruction Target')

    dot.render('mae_temporal_macro', cleanup=True)
    print("Temporal architecture diagram saved to mae_temporal_macro.png")


if __name__ == "__main__":
    generate_core_diagram()
    generate_temporal_diagram()