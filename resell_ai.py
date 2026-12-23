print("=== RESELL AI ===")

marca = input("Marca de la prenda: ")
precio_compra = float(input("Precio de compra (€): "))
precio_venta = float(input("Precio estimado de venta (€): "))
gastos = float(input("Otros gastos (€): "))

beneficio = precio_venta - precio_compra - gastos

print("\n=== ANALISIS ===")
print("Marca:", marca)
print("Beneficio estimado:", round(beneficio, 2), "€")

if beneficio > 0:
    print("¡Puede ser una oportunidad!")
else:
    print("No parece rentable.")

input("\nPulsa ENTER para cerrar...")