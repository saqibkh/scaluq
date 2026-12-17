import numpy as np
import scaluq as sq

state = sq.StateVector(14, space="auto")
matrix = np.array([[0, 1], [1, 0]], dtype=complex)
gate = sq.gate.DenseMatrix([0], matrix, precision=state.prec, space=state.space)
gate.update_quantum_state(state)
print(state.prec, state.space, state.get_amplitude_at(1))
