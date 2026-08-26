import pypulseq as pp

seq = pp.Sequence()
seq.read(r"C:\Users\julie\Downloads\Martinos_Center\07_08_26\tk_pns_project\Pulseq_files\pns_pulse_028.seq")
seq.plot()  # affiche RF, gradients Gx/Gy/Gz, ADC dans le temps