"""Additional authored audit scenes. Existing development/old audit scenes serve as gate, not blind data."""
import transfer_world as tw
w=tw.w
RAW='''
Düğme koptu|Düğme kopar|düğmenin kopması|iğneyi çıkardım|iğneyi çıkarırım
Bisiklet zinciri çıktı|Bisiklet zinciri çıkar|bisiklet zincirinin çıkması|kenarda durdum|kenarda dururum
Karpuz yarıldı|Karpuz yarılır|karpuzun yarılması|dilimleri tabağa koydum|dilimleri tabağa koyarım
Karton ıslandı|Karton ıslanır|kartonun ıslanması|kuru kutu getirdim|kuru kutu getiririm
Silecek takıldı|Silecek takılır|sileceğin takılması|arabayı durdurdum|arabayı durdururum
Çaydanlık taştı|Çaydanlık taşar|çaydanlığın taşması|ocağı kıstım|ocağı kısarım
Kablo gevşedi|Kablo gevşer|kablonun gevşemesi|bağlantıyı sıktım|bağlantıyı sıkarım
Duvar çatladı|Duvar çatlar|duvarın çatlaması|fotoğrafını çektim|fotoğrafını çekerim
Kumanda çalışmadı|Kumanda çalışmaz|kumandanın çalışmaması|pilleri değiştirdim|pilleri değiştiririm
Top söndü|Top söner|topun sönmesi|pompayı çıkardım|pompayı çıkarırım
Tava çizildi|Tava çizilir|tavanın çizilmesi|başka tava kullandım|başka tava kullanırım
Kuş öttü|Kuş öter|kuşun ötmesi|pencereye yaklaştım|pencereye yaklaşırım
Kutu ezildi|Kutu ezilir|kutunun ezilmesi|içindekileri kontrol ettim|içindekileri kontrol ederim
Bahçe kapısı açıldı|Bahçe kapısı açılır|bahçe kapısının açılması|avluya çıktım|avluya çıkarım
Halı kirlendi|Halı kirlenir|halının kirlenmesi|fırçayı getirdim|fırçayı getiririm
Dosya yırtıldı|Dosya yırtılır|dosyanın yırtılması|evrakları taşıdım|evrakları taşırım
'''
start=len(w.SCENES);w.SCENES.extend([x.split('|') for x in RAW.strip().splitlines()]);w.SPLITS['gate']=list(w.SPLITS['dev'])+list(w.SPLITS['audit'])[:8];w.SPLITS['continuity_audit']=range(start,len(w.SCENES))
FAMILIES=tw.FAMILIES;KS=(1,10)
def panels(f):return {s:{'new':w.rows(s,[f]),'old':w.rows(s,range(5))} for s in ('gate','continuity_audit')}
