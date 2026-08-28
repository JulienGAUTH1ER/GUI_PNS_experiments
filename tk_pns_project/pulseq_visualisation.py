import pypulseq as pp

seq = pp.Sequence()
seq.read(r"C:\Users\julie\Downloads\Martinos_Center\07_08_26\tk_pns_project\Pulseq_files\subject_30\pns_pulse_010_tau200us_axisX.seq")
seq.plot()  # affiche RF, gradients Gx/Gy/Gz, ADC dans le temps

# Regarder si on peut utiliser pypulseq sans avoir à installer pulseq sur le système