from modules.pipeline import BarcodeProcessor

bp = BarcodeProcessor()
# one = bp.process_image("data/2025-07-18 11.23.28.jpg", save_debug=True, save_final=True)
# print(one)

# all_results = bp.process_folder("data", save_debug=True, save_final=True)
# print(len(all_results))


report = bp.process_folder_with_reports('data', save_debug=False, save_final=True)
print(report['datetime_dir'])
print(len(report['no_codes']), len(report['mismatch']),
      len(report['missing_or_short_label']), len(report['others']))