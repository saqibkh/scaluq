import scaluq as sq

sq.load_profile()
with sq.use_auto_space():
    state = sq.StateVector(14)
    partner = sq.StateVector(14, space=sq.space_of(state))
print(sq.space_of(state))
