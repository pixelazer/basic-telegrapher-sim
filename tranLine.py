'''
Transmission line problem simulation.

Two parallel transmission lines can be broken down into:
    L - The inductance of the line
    R - The resistance of the line
    (as the line is an A/C-carrying conductor)
    C - The capacitative effect present between the two lines
    (as the two lines are parallel conductors separated by a dielectric, 
    introducing a capacitative effect)
    G - The conductance between the two lines

We will ignore
    R, assuming the lines are perfect conductors
    G, assuming there is no flow between the lines.

Our job is :
"Analyze an arbitrary transmission line excited by a Thévenin voltage source
and terminated by a load using the finite-difference time-domain approximation.
Output the load and source voltages and currents as a function of time."
'''

import numpy as np
from matplotlib import pyplot as pylt

class Load:
    def __init__(self, resistance: int | float) -> None:
        '''
        Class to hold data and functions regarding a source.
        Parameters:
        resistance : (int)  Resistance of the load
        '''
        self.resistance = resistance

class Source:
    def __init__(self, voltage: np.ndarray, resistance: int) -> None:
        '''
        Class to hold data and functions about a line.
        Important - use Source.ret_v() to obtain voltage!
        Parameters:
        voltage    : (int)  Voltage of the source
        resistance : (int)  Resistance of the source
        '''
        self.voltage = voltage
        self.resistance = resistance
        self.i = -1

    def ret_v(self):
        '''
        Returns current voltage of the source and updates to the next value.
        Allows for time-varying voltages (sinusoidal, pulse, etc.)
        '''
        self.i += 1

        return self.voltage[self.i % len(self.voltage)]

class Line:
    def __init__(self, len: int, l: float, c: float, steps: int, load: Load | None = None, source: Source | None = None) -> None:
        '''
        Class to hold data and functions regarding a line.
        Parameters:
        len : (int)     Length of the line, meters
        l   : (float)   Inductance of the line
        c   : (float)   Capacitance of the lines
        steps:(int)     Number of steps to divide the line into 
                        (must be small w.r.t  wavelength considered)
        load : (Load)   Load of the line. Defaults to a simple 0 ohm wire 
        source:(Source) Source of the line.
        '''
        # --- BASIC VARIABLES ---
        # Inductance
        self.inductance : float = l
        # Capacitance
        self.capacitance : float = c
        # Line length
        self.len : int = len

        # --- DERIVED VARIABLES ---
        # Impedance - sqrt(L / C)
        self.impedance = np.sqrt(self.inductance / self.capacitance)
        # Wave velocity - 1 / sqrt(L * C)
        self.vel : float = 1/(np.sqrt(self.inductance*self.capacitance))
        # Space step
        self.dx : float = len/steps
        # Time step - dx/v
        self.dt : float = self.dx/self.vel

        # --- VOLTAGE AND CURRENT ARRAYS ---
        # We add 1 node to the end of the array to act as the load.
        self.voltages : np.ndarray = np.zeros(int(self.len * steps) + 1)
        self.currents : np.ndarray = np.zeros(int(self.len * steps - 1) + 1)
        # Time step array
        self.time_steps = np.arange(0, 500) * self.dt

        # --- LOAD AND SOURCE ---
        if load is not None:
            self.load = load
        else:
            self.load = Load(0)

        if source is not None:
            self.source = source
        else:
            pass

    def voltage_step(self) -> tuple[float, float]:
        '''
        Update all voltages.
        Returns a tuple of two floats.
        (source voltage, load voltage)
        '''
        # Update line voltages [1 to (end - 1)]
        self.voltages[1:-1] -= (self.dt / (self.capacitance * self.dx)) * (self.currents[1:] - self.currents[:-1])

        # This term appears repeatedly in load and source calculations,
        # hence we pre-calculate it.
        tempA = ((self.capacitance * self.dx) / (2 * self.dt))

        # Update voltage at load
        tempB = 1 / (2 * self.load.resistance)
        self.voltages[-1] = ((tempA - tempB) / (tempA + tempB)) * self.voltages[-1] + (self.currents[-1] / (tempA + tempB))

        # Update voltage at source
        tempB = 1 / (2 * self.source.resistance)
        self.voltages[0] = ((tempA - tempB) * self.voltages[0] - self.currents[0] + (self.source.ret_v() / self.source.resistance)) / (tempA + tempB)

        ''' A note on the two constants used.
        tempA dictates how much the voltage at a node resists change
        based on the current flowing into it over one-half of a time step.
        It is the capacitance of a single cell divided by 2*dt.
        tempB is the half of the admittance of the load. 
        Admittance is willingness of a circuit to allow AC current to pass.
        It includes conductance as well as factors such as capacitors or
        inductors ("susceptance") '''

        return (self.voltages[0], self.voltages[-1])

    def current_step(self) -> tuple[float, float]:
        '''
        Update all currents.
        '''
        self.currents[:] -= (self.dt / (self.inductance * self.dx)) * (self.voltages[1:] - self.voltages[:-1])

        return (self.currents[0], self.currents[-1])

    def update(self) -> tuple[tuple[float, float], tuple[float, float]]:
        '''
        Function so the programmer (lazy) does not need to call voltage and current steps separately.
        Voltage MUST be updated before current, even when called outside this.
        '''
        return (self.voltage_step(), self.current_step())



def main() -> None:
    reps = 1000
    dt = 5.0 * (10**-11)
    time_steps = np.arange(0, reps) * dt
    
    # Generate a Gaussian pulse to use as source voltage
    t0 = 50 * dt
    sigma = 10 * dt
    source_voltage = np.exp(-((time_steps - t0)**2) / (2 * sigma**2))

    pylt.plot(source_voltage)
    pylt.show()

    source = Source(source_voltage, 16)

    load = Load(16)

    line = Line(1, 2.5*(10**-9), 10.0*(10**-12), 100, load, source)
    print(f"Velocity of wave in the given line is : {line.vel} m/s")
    print(f"Assumed space step is : {line.dx} m")
    print(f"Calculated time division is : {line.dt} s")
    print(f"Source voltage varies from {min(line.source.voltage)} to {max(line.source.voltage)}")
    print(f"Source resistance is {line.source.resistance} and load resistance is {line.load.resistance}")
    print(f"Calculated characteristic impedance of line = {line.impedance}")

    if input("\nForce Therevin condition? (y/n) : ") == 'y':
        line.load = Load(line.impedance)

    source_v = []
    source_c = []
    load_v = []
    load_c = []

    while reps > 0:
        temp = line.update()

        source_v.append(temp[0][0])
        source_c.append(temp[1][0])
        load_v.append(temp[0][1])
        load_c.append(temp[1][1])

        reps -= 1

    pylt.plot(source_v, 'r', label='Source Voltage')
    pylt.plot(source_c, 'b', label = 'Source Current')
    pylt.plot(load_v, 'k', label='Load Voltage')
    pylt.plot(load_c, 'y', label='Load Current')

    pylt.legend(loc="upper right")
    pylt.show()

if __name__ == "__main__":
    main()
